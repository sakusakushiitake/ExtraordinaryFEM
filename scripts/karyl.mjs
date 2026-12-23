// Anemone -> Karyl via Paseo. See AGENTS.md for setup and examples.
import fs from 'node:fs';
import {execFileSync} from 'node:child_process';
import {createHash, randomUUID} from 'node:crypto';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {DaemonClient} from '../.cache/paseo/node_modules/@getpaseo/client/dist/daemon-client.js';

process.chdir(fileURLToPath(new URL('../', import.meta.url)));
const [task, ...args] = process.argv.slice(2);
if (!['sync', 'check', 'deploy', 'install', 'build', 'test', 'solve', 'gui', 'collect'].includes(task))
  throw Error('Expected sync | check | deploy | install | build | test | solve | gui | collect <job>');
const job = task === 'collect' ? args[0] : 'karyl-' + randomUUID();
if (!/^karyl-[a-f0-9-]{36}$/.test(job)) throw Error('Invalid job');
const folder = 'runs/' + job;
const cwd = 'D:/Project/ExtraordinaryFEM';
const c = new DaemonClient({url:'ws://100.99.142.93:6767/ws', clientId:randomUUID(), clientType:'cli'});
const read = async (path, limit = 32 * 1024 ** 2) =>
  Buffer.from((await c.readFile(cwd, path, undefined, limit, 120000)).bytes);

async function create(parentPath, name, kind) {
  const res = await c.createFileEntry({cwd, parentPath, name, kind});
  if (!res.success) throw Error(JSON.stringify(res.error));
}

async function put(name, bytes) {
  const path = folder + '/' + name;
  await create(folder, name, 'file');
  const empty = await c.readFile(cwd, path);
  const res = await c.writeFile({cwd, path, expectedModifiedAt:empty.modifiedAt,
    content:bytes.toString('base64'), contentEncoding:'base64'});
  if (res.status !== 'written' || res.size !== bytes.length) throw Error(JSON.stringify(res));
}

async function submit() {
  const zip = folder + '/src.zip';
  const options = task === 'deploy' ? ['--deploy'] : [];
  execFileSync('.runtime/Scripts/python.exe', ['scripts/karyl.py', '--pack', zip, ...options]);
  const bytes = fs.readFileSync(zip);
  fs.unlinkSync(zip);
  const sha = createHash('sha256').update(bytes).digest('hex');
  await create('runs', job, 'directory');
  await put('worker.py', fs.readFileSync('scripts/karyl.py'));
  await put('task.json', Buffer.from(JSON.stringify([task, ...args])));
  const step = 512 * 1024;
  let count = 0;
  for (let i = 0; i < bytes.length; i += step)
    await put(String(count++), bytes.subarray(i, i + step));
  console.log('Snapshot', sha, bytes.length, 'bytes');
  const command = '.runtime\\Scripts\\python.exe -I -X utf8 -u ' + folder +
    '/worker.py --worker ' + job + ' ' + sha + ' ' + count + ' > ' + folder + '/run.log 2>&1';
  const result = await c.createTerminal(cwd, job, undefined, {
    workspaceId:'wks_f176ad02297df926', command:'cmd.exe', args:['/d','/c',command]});
  if (!result.terminal) throw Error(JSON.stringify(result.error));
}

async function collect() {
  for (let i = 0; i < 1440; i++) {
    let status;
    try { status = (await read(folder+'/status.txt')).toString(); }
    catch (e) {
      if (i < 6 || i % 6 === 0) {
        const log = await read(folder+'/run.log').catch(error => {
          if (i >= 6) throw error;
          return null;
        });
        if (!log) { await sleep(5000); continue; }
        fs.writeFileSync(folder+'/run.log', log);
        if (i % 6 === 0) console.log(log.toString().trim().slice(-240));
      }
      await sleep(5000);
      continue;
    }
    if (!/^-?\d+$/.test(status)) throw Error('Invalid status');
    for (const name of ['run.log','task.json','status.txt'])
      fs.writeFileSync(folder+'/'+name, await read(folder+'/'+name));
    console.log(fs.readFileSync(folder+'/run.log','utf8').slice(-1300));
    if (status === '0' && JSON.parse(fs.readFileSync(folder+'/task.json'))[0] === 'solve')
      fs.writeFileSync(folder+'/result.h5', await read(folder+'/result.h5', 256*1024**2));
    process.exitCode = Number(status);
    return;
  }
  throw Error('Timed out waiting for job');
}

console.log(folder);
fs.mkdirSync(folder, {recursive:true});
const timeout = setTimeout(() => { console.error('Karyl connection timeout'); process.exit(1); }, 30000);
try {
  await c.connect();
  clearTimeout(timeout);
  if (c.getLastServerInfoMessage()?.serverId !== 'srv_ef-XCAPs4N4q') throw Error('Unexpected server');
  if (task !== 'collect') await submit();
  await collect();
} finally {
  await c.close();
}

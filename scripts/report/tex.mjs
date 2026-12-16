import {readFileSync} from "node:fs"
import katex from 'katex'

const formulas=JSON.parse(readFileSync(0,'utf8'))
const output=formulas.map(({tex,displayMode})=>
   katex.renderToString(tex, {displayMode,output:"htmlAndMathml",strict:"error",throwOnError:true,trust:false}))
process.stdout.write(JSON.stringify(output))

"""Portable collision pins, solver adapters and provenance."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from extraordinaryfem import MixtureStudy, Project, Result, chemistry
from extraordinaryfem import physics_db as db
from extraordinaryfem.mixtures import data_directory
from extraordinaryfem.oxygen import _chemistry

ORIGIN = {"source": "laboratory", "rationale": "sensitivity"}
DATA = data_directory()
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("EFEM_PHYSICS_DB", str(tmp_path))
    return db.PhysicsDB()


def fixture(order=(0, 1, 2)):
    return "".join(
        [
            "ELASTIC\nAr\n0\n-----\n0 1e-19\n200 1e-19\n-----\n",
            "EXCITATION\nAr -> Ar(meta)\n11\n-----\n11 0\n200 1e-21\n-----\n",
            "IONIZATION\nAr -> Ar+\n15\n-----\n15 0\n200 1e-20\n-----\n",
        ][i]
        for i in order
    ).encode()


def add(store, raw, version="1", **kw):
    draft = db.inspect_lxcat(raw)
    return store.add(
        draft,
        [raw],
        source="fixture",
        dataset_id="fixture",
        version=version,
        confirm_bindings=draft["semantic_bindings"],
        **kw,
    )


def test_legacy():
    p = Project.from_template()
    data = p.model.model_dump()
    assert data["physics"] is None
    other = Project({k: v for k, v in data.items() if k != "physics"})
    assert other.model.model_dump_json() == p.model.model_dump_json()
    assert p.species_catalog() == other.species_catalog()
    assert chemistry.load() is chemistry.load(other.model.chemistry)
    assert chemistry.for_model(p.model)[0]["Ar_ion"] is chemistry.for_model(other.model)[0]["Ar_ion"]
    assert MixtureStudy(gas={"Ar": 1}).model_dump()["physics"] is None


@pytest.mark.parametrize(
    "name,driver",
    [
        ("swp_300mm", "Ar/N2"),
        ("swp_he_n2", "GeneralPlasma"),
        ("swp_sih4_ar", "CoupledDriver"),
        (None, "MixtureStudy"),
    ],
)
def test_sources(name, driver):
    target = (
        Project.from_template(name)
        if name
        else MixtureStudy(gas={"Ar": 1}, field_td=200, frequency=0).run()
    )
    r = db.provenance_report(target)
    assert r["driver"] == driver and r["experimentally_validated"] is False
    for fmt in ("markdown", "bibtex", "json"):
        out = db.export_citations(r, fmt)
        assert out and str(ROOT) not in out and out == db.export_citations(target, fmt)


def test_digests(store, monkeypatch):
    r = add(store, fixture())
    p = Project.from_template().with_physics_dataset("Ar", r.key)
    first = p.provenance(store)
    orig = store.get

    def edited(key):
        rev = orig(key)
        rev.sources[0].title = "edited"
        return rev

    monkeypatch.setattr(store, "get", edited)
    second = p.provenance(store)
    assert first["physics_digest"] == second["physics_digest"]
    assert first["bibliographic_digest"] != second["bibliographic_digest"]
    assert len(db.provenance_report()["effective_datasets"]) >= 20


@pytest.mark.parametrize(
    "value",
    [
        "C:/local",
        r"C:\private",
        "/tmp/x",
        "see /Users/test",
        "file:///local",
        "/home/u",
        "x\ny",
        r"\\server",
    ],
)
def test_private(value):
    with pytest.raises(ValueError):
        db.SourceRecord(id="x", version="1", title=value, origin="assumed", license="unknown")
    with pytest.raises(ValueError):
        db.ReactionOverride(op="disable", reaction_id="r", source=value, rationale="test")


def test_revisions(store):
    raw = fixture()
    r = add(store, raw)
    assert add(store, raw) == r
    with pytest.raises(ValueError):
        add(store, fixture((2, 0, 1)))
    with pytest.raises(ValueError):
        store.remove(db.IAA)
    other = fixture((2, 1, 0))
    draft = db.inspect_lxcat(other)
    new, diff = store.replace(r.key, draft, other, source="test", new_version="2", confirm_bindings=True)
    assert diff["raw_sha256_changed"] and diff["binding_diffs"]
    for rev in (r, new):
        assert store.load_blocks(rev.key)[1]["Ar:momentum"]
        store.remove(rev.key)
        assert store.get(rev.key).archived and rev.key not in [x.key for x in store.list()]
        store.restore(rev.key)
        with pytest.raises(ValueError):
            store.remove(rev.key, purge=True)
        store.remove(rev.key, purge=True, force=True)
        assert not (store.root / "blobs" / rev.raw_sha256).exists()


def test_external(store):
    path = store.root / "external.txt"
    path.write_bytes(fixture())
    r = add(store, path, storage="external_ref")
    assert str(path.parent) not in r.model_dump_json()
    store.load_blocks(r.key)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError):
        store.load_blocks(r.key)


def test_ambiguity(store):
    raw = fixture().replace(b"ELASTIC", b"EFFECTIVE").replace(b"1e-19", b"1e-24")
    assert "EFFECTIVE" in str(db.inspect_lxcat(raw)["ambiguities"])
    with pytest.raises(ValueError, match="negative elastic"):
        add(store, raw)
    with pytest.raises(ValueError):
        add(store, fixture().replace(b"200 1e-19", b"0 1e-19"))
    raw = fixture((0, 1))
    assert "missing_binding" in str(db.inspect_lxcat(raw)["ambiguities"])
    r = add(store, raw, allow_incomplete=True)
    with pytest.raises(ValueError, match="missing"):
        db.resolve(db.PhysicsSelection(datasets={"Ar": r.key}), "Ar")
    raw = fixture((0, 2, 2))
    assert "duplicate" in str(db.inspect_lxcat(raw)["ambiguities"])
    with pytest.raises(ValueError):
        add(store, raw, "3")


def test_synthetic_order(store):
    results = []
    for j, order in enumerate(((0, 1, 2), (2, 0, 1))):
        rev = add(store, fixture(order), str(j))
        results.append(
            MixtureStudy(
                gas={"Ar": 1}, frequency=0, field_td=30, physics={"datasets": {"Ar": rev.key}}
            ).run()["solution"]["mobility_N"]
        )
    assert results[0] == results[1]


REAL_ORDER = [("He", "swp_he_n2"), ("H2", "swp_ar_h2")]


def shuffled_revision(store, gas):
    """Register the phase8 LXCat file for ``gas`` with its processes in reverse order."""
    if not (DATA / (gas + "_LXCat.txt")).is_file():
        pytest.skip("Missing phase8")
    raw = (DATA / (gas + "_LXCat.txt")).read_text(encoding="utf-8-sig")
    pieces = re.split(r"(?m)(?=^(?:ELASTIC|EXCITATION|IONIZATION)$)", raw)
    shuffled = "\n".join(reversed(pieces[1:])).encode()
    files = [shuffled]
    if gas == "H2":
        files.append((DATA / "H2_rot_LXCat.txt").read_bytes())
    draft = db.inspect_lxcat(
        shuffled, target=gas, rotation_file_or_bytes=files[-1] if gas == "H2" else None
    )
    if gas == "H2":
        assert "ortho" in str(draft["ambiguities"])
    return store.add(
        draft, files, dataset_id="shuffled", version="1", source="test", confirm_bindings=True
    )


@pytest.mark.parametrize("gas,template", REAL_ORDER)
def test_real_order(store, gas, template):
    """Process order does not change the parsed dataset or the swarm solution."""
    rev = shuffled_revision(store, gas)
    pin = {"datasets": {gas: rev.key}}
    opts = {"gas": {gas: 1}, "frequency": 0, "field_td": 100}
    a, b = [MixtureStudy(**opts, physics=s).run()["solution"] for s in (None, pin)]
    assert a["mobility_N"] == pytest.approx(b["mobility_N"], rel=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("gas,template", REAL_ORDER)
def test_real_order_chamber(store, gas, template, tmp_path):
    """The reordered dataset reproduces the 2D chamber solve and its HDF5 provenance."""
    rev = shuffled_revision(store, gas)
    p = Project.from_template(template)
    legacy = p.solve()
    result = p.with_physics_dataset(gas, rev.key).solve()
    np.testing.assert_allclose(result.nodes["ne"], legacy.nodes["ne"], rtol=1e-6)
    for r in (legacy, result):
        path = tmp_path / "result.h5"
        r.save(path)
        restored = Result.load(path)
        assert restored.provenance()["reconstructed_from_legacy_metadata"] == (r is legacy)
        assert restored.export_citations() == r.export_citations()


def test_rate_keys():
    p = Project.from_template()
    base = chemistry.for_model(p.model)[0]
    p.with_channel_override(target="Ar", binding="Ar:ionization", op="scale", scale=0.9, **ORIGIN)
    changed = chemistry.for_model(p.model)[0]
    assert not np.array_equal(base["Ar_ion"], changed["Ar_ion"])
    p.with_reaction_override(op="disable", reaction_id="Ar_pool", **ORIGIN)
    assert chemistry.for_model(p.model)[0]["rx_event_Ar_pool"][0] == 0
    with pytest.raises(ValueError, match="native-only"):
        db.mechanism(p.with_reaction_override(op="disable", reaction_id="rx_R25", **ORIGIN).model)
    with pytest.raises(ValueError, match="conservation"):
        db.mechanism(
            Project.from_template()
            .with_reaction_override(
                op="add",
                reaction_id="bad",
                prefactor=1,
                reactants={"Ar": 1},
                products={"N": 1},
                **ORIGIN,
            )
            .model
        )


@pytest.mark.parametrize("op", ["scale", "disable", "replace", "add"])
def test_reactions(op):
    opts = dict(op=op, **ORIGIN)
    if op == "scale":
        opts["scale"] = 0.5
    if op in ("replace", "add"):
        opts["prefactor"] = 1e-17
    for template, id in [("swp_300mm", "Ar_pool"), ("swp_he_n2", "dissociative_recombination")]:
        p = Project.from_template(template)
        if op == "add":
            opts.update(reactants={"N": 2}, products={"N2": 1})
        p.with_reaction_override(reaction_id="extra" if op == "add" else id, **opts)
        if template == "swp_300mm":
            from extraordinaryfem.chem_model import legacy_network

            nets = [legacy_network(m).compile() for m in (p.model.mechanism, db.mechanism(p.model))]
            moments = {}
        else:
            nets = [_chemistry(p.model.parameters, sel) for sel in (None, p.model.physics)]
            moments = {
                "k/" + k: 1e-14 for k in ("He/1", "He/43", "N/11", "N2/1", "N2/17", "N2/27", "N2/23")
            }
        a, b = [
            net.context({k: 1e16 for k in net.gas}, Te=3, Tg=300, moments=moments)["source"]
            for net in nets
        ]
        assert not np.array_equal(a, b)


@pytest.mark.parametrize("op", ["scale", "disable", "replace"])
def test_channel(op):
    kwargs = dict(target="Ar", binding="ionization", op=op, **ORIGIN)
    if op == "replace":
        kwargs.update(energy_ev=[15.76, 120], sigma_m2=[0, 1e-20])
    if op == "scale":
        kwargs["scale"] = 0.5
    opts = {"gas": {"Ar": 1}, "frequency": 0, "field_td": 100}
    a, b = [
        MixtureStudy(**opts, physics=s).run()["solution"]
        for s in (None, {"channel_overrides": [kwargs]})
    ]
    assert a["ionization_N"] != b["ionization_N"]


@pytest.mark.slow
@pytest.mark.parametrize("op", ["scale", "disable", "replace", "add"])
def test_ammonia(op):
    if not (DATA / "NH3_LXCat.txt").is_file():
        pytest.skip("Missing phase8")
    draft = db.inspect_lxcat(DATA / "NH3_LXCat.txt", rotation_file_or_bytes=DATA / "NH3_rot_LXCat.txt")
    assert "DISSOCIATIVE" in str(draft["ambiguities"])
    spec = json.loads((ROOT / "examples/ammonia.json").read_bytes())
    override = dict(op=op, reaction_id="electron_NH3_11", **ORIGIN)
    if op == "scale":
        override["scale"] = 0.5
    if op in ("replace", "add"):
        override.update(prefactor=1e-15)
    if op == "add":
        override.update(
            reaction_id="extra", reactants={"e": 1, "NH3": 1}, products={"e": 2, "NH3_plus": 1}
        )
    a, b = [MixtureStudy(**spec, physics=s).run() for s in (None, {"reaction_overrides": [override]})]
    assert a["density_m3"]["NH3_plus"] != b["density_m3"]["NH3_plus"]


def test_archive_integrity_and_atomic_write(store, monkeypatch):
    r = add(store, fixture())
    store.remove(r.key)
    (store.root / "blobs" / r.raw_sha256).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash"):
        store.restore(r.key)
    assert store.get(r.key).archived

    def fail(*args):
        raise OSError("Interrupted")

    from extraordinaryfem.physics import store as physics_store
    monkeypatch.setattr(physics_store.os, "replace", fail)
    with pytest.raises(OSError):
        add(store, fixture(), "other")
    assert not (store.root / "manifests" / "fixture@other.json").exists()


def test_builtin_pin():
    p = Project.from_template()
    a = chemistry.for_model(p.model)[0]
    b = chemistry.for_model(p.with_physics_dataset("N2", db.IAA).model)[0]
    for key in ("N2_ion", "N2_diss", "Ar_ion"):
        np.testing.assert_array_equal(a[key], b[key])


def test_one_to_many(store):
    raw = fixture((0, 1, 1, 1, 2))
    draft = db.inspect_lxcat(raw)
    assert draft["semantic_bindings"]["Ar:metastable"] == [1, 2, 3]
    r = add(store, raw)
    selection = db.PhysicsSelection(datasets={"Ar": r.key})
    blocks, sums, _ = db.resolve(selection, "Ar", coupled=True)
    assert sums == {"Ar/8": ["Ar/1003"]}
    scale = db.ChannelOverride(target="Ar", binding="metastable", op="scale", scale=0.5, **ORIGIN)
    before, bindings, _ = store.load_blocks(r.key)
    after, _ = db.apply_channel_overrides(before, bindings, [scale])
    for i in (1, 2, 3):
        np.testing.assert_array_equal(after[i].sigma, 0.5 * before[i].sigma)
    assert len(blocks) == len(before)


@pytest.mark.slow
@pytest.mark.parametrize(
    "template,gas,event", [("swp_300mm", "Ar", "Ar_pool"), ("swp_he_n2", "He", "penning_mol")]
)
def test_solved_overrides(template, gas, event):
    if gas == "He" and not (DATA / "He_LXCat.txt").is_file():
        pytest.skip("Missing phase8")
    p = Project.from_template(template)
    a = p.solve()
    p.with_channel_override(op="scale", target=gas, binding="ionization", scale=0.98, **ORIGIN)
    b = p.solve()
    p.with_reaction_override(op="scale", reaction_id=event, scale=0.95, **ORIGIN)
    c = p.solve()
    for first, second in ((a, b), (b, c)):
        assert first.provenance()["physics_digest"] != second.provenance()["physics_digest"]
        assert not np.allclose(first.nodes["ne"], second.nodes["ne"], rtol=1e-8)


def rotating(weight):
    """Ar fixture plus two rotation blocks. Only the J=1 statistical weight varies."""
    return fixture() + "".join(
        f"ROTATION\nAr -> Ar(J={a}-{b})\n{lo}\n{hi}\n-----\n{thr} 0\n200 1e-21\n-----\n"
        for a, b, lo, hi, thr in (
            (0, 2, "0 1", "0.01 5", 0.01),
            (1, 3, f"0.005 {weight}", "0.02 7", 0.015),
        )
    ).encode()


def test_level_identity(store):
    first, second = (add(store, rotating(w), str(w)) for w in (3, 9))
    a, b = (
        [x for x in r.blocks if x["process"] == "rotation"] for r in (first, second)
    )
    assert [x["curve_sha256"] for x in a] == [x["curve_sha256"] for x in b]
    assert [x["threshold_ev"] for x in a] == [x["threshold_ev"] for x in b]
    assert a[1]["levels"][0] == ["Ar", "unclassified", 1, 0.005, 3.0]
    assert first.normalized_sha256 != second.normalized_sha256
    projects = [Project.from_template().with_physics_dataset("Ar", r.key) for r in (first, second)]
    digests = [p.provenance(store)["physics_digest"] for p in projects]
    keys = [db.rate_key(p.model) for p in projects]
    assert digests[0] != digests[1] and keys[0] != keys[1]
    # The toy curves are too coarse for a Boltzmann sweep; a Maxwellian table
    # exercises the same cache and population weighting.
    misses = chemistry.rate_table.cache_info().misses
    tables = [chemistry.rate_table(k, "maxwellian", 0.1, 300.0, 100.0, 0.0)[0] for k in keys]
    assert chemistry.rate_table.cache_info().misses == misses + 2
    assert tables[0] is not tables[1]
    assert not np.allclose(tables[0]["Ar_rotation"], tables[1]["Ar_rotation"], rtol=1e-3, atol=0)
    # Level-free bundled identities are unchanged.
    assert "levels" not in store.get(db.IAA).blocks[0]
    assert db.rate_key(Project.from_template().model) == chemistry.BUILTIN


def nitrogen():
    rows = [
        ("ELASTIC", "N2", "0", [(0, 1e-19), (200, 1e-19)]),
        ("IONIZATION", "N2 -> N2+", "15.6", [(15.6, 0), (200, 2e-20)]),
        ("EXCITATION", "N2 -> N2(A3)", "6.2", [(6.2, 0), (200, 1e-21)]),
        ("EXCITATION", "N2 -> N2(B3)", "7.4", [(7.4, 0), (200, 1e-21)]),
        ("EXCITATION", "N2 -> N2(C3)", "11", [(11, 0), (200, 1e-21)]),
        ("EXCITATION", "N2 -> N + N (diss)", "9.8", [(9.8, 0), (200, 1e-21)]),
    ]
    return "".join(
        f"{k}\n{label}\n{thr}\n-----\n" + "".join(f"{e} {s}\n" for e, s in pts) + "-----\n"
        for k, label, thr, pts in rows
    ).encode()


def test_iaa_backing(store):
    raw = nitrogen()
    draft = db.inspect_lxcat(raw, target="N2")
    n2 = store.add(
        draft, [raw], source="lab", dataset_id="n2", version="1",
        confirm_bindings=draft["semantic_bindings"],
    )
    ar = add(store, fixture())
    custom = db.rate_key(Project.from_template().with_physics_dataset("N2", n2.key).model)
    pinned = db.rate_key(Project.from_template().with_physics_dataset("N2", db.IAA).model)
    assert not custom.di_rows and len(pinned.di_rows) == 1
    assert custom.iaa == {"Ar", "N"} and pinned.iaa == {"Ar", "N", "N2"}
    u = np.linspace(0.1, 100, 400)
    labels = [(r[0], r[2]) for r in chemistry.channels_on_grid(custom, u, 300.0)]
    assert ("N2", "di") not in labels and ("N2", "ion") in labels
    assert ("N2", "di") in [(r[0], r[2]) for r in chemistry.channels_on_grid(pinned, u, 300.0)]
    for kw in ({"n2_predissociation": "iaa_full"}, {"n_excited_model": "state_resolved"}):
        with pytest.raises(ValueError, match="custom dataset"):
            chemistry.CrossSections(custom, **kw)
        chemistry.CrossSections(pinned, **kw)
    argon = db.rate_key(Project.from_template().with_physics_dataset("Ar", ar.key).model)
    with pytest.raises(ValueError, match="custom dataset"):
        chemistry.CrossSections(argon, ar_resonance_model="two_state")
    chemistry.CrossSections(pinned, ar_resonance_model="two_state")


def hydrogen_fixture():
    rows = [
        ("ELASTIC", "H2", "0", 0),
        ("EXCITATION", "H2 -> H2(v=1)", "0.516", 0.516),
        ("EXCITATION", "H2 -> H2(v=2)", "1.0", 1.0),
        ("EXCITATION", "H2 -> H(1s)+H(1s)", "8.9", 8.9),
        ("IONIZATION", "H2 -> H2+", "15.4", 15.4),
        ("IONIZATION", "H2 -> H + H+", "18.1", 18.1),
    ]
    return "".join(
        f"{k}\n{label}\n{thr}\n-----\n{e} {1e-19 if k == 'ELASTIC' else 0}\n200 1e-20\n-----\n"
        for k, label, thr, e in rows
    ).encode()


@pytest.mark.parametrize(
    "products,ok", [({"e": 2, "H_plus": 1, "H": 1}, False), ({"e": 2, "H2_plus": 1}, True)]
)
def test_coupled_products(store, products, ok):
    raw = hydrogen_fixture()
    draft = db.inspect_lxcat(raw, target="H2")
    bindings = [
        {"key": k, "blocks": v} | ({"products": products} if k == "H2:ionization" else {})
        for k, v in draft["semantic_bindings"].items()
    ]
    rev = store.add(
        draft, [raw], source="lab", dataset_id="h2", version=str(ok), confirm_bindings=bindings
    )
    selection = db.PhysicsSelection(datasets={"H2": rev.key})
    db.resolve(selection, "H2")  # Separate quadrature keeps declared products.
    if ok:
        db.resolve(selection, "H2", coupled=True)
    else:
        with pytest.raises(ValueError, match="H2:ionization"):
            db.resolve(selection, "H2", coupled=True)


@pytest.mark.slow
def test_trust_source(store):
    from extraordinaryfem.result import assessment

    def data_source(metadata):
        return assessment({"converged": True}, [], {}, metadata)["provenance"]["data_source"]

    p = Project.from_template()
    legacy = p.solve()
    assert "physics_provenance" not in legacy.metadata
    assert legacy.assessment["provenance"]["data_source"] == "verified_literature"
    p.with_channel_override(op="scale", target="Ar", binding="ionization", scale=0.98, **ORIGIN)
    r = p.solve()
    assert r.assessment["provenance"]["data_source"] == "user_supplied"
    pinned = Project.from_template().with_physics_dataset("Ar", db.IAA)
    meta = {"physics_provenance": pinned.provenance(), "chemistry": chemistry.metadata()}
    assert data_source(meta) == "verified_literature"
    custom = Project.from_template().with_physics_dataset("Ar", add(store, fixture()).key)
    meta["physics_provenance"] = custom.provenance(store)
    assert data_source(meta) == "user_supplied"


def test_omitted_legacy_citations(tmp_path, monkeypatch):
    monkeypatch.setenv("EFEM_HOME", str(tmp_path))
    block = "{}\n{}\n{}\n-----\n{} 0\n200 1e-20\n-----\n"
    raw = "".join(
        [
            block.format("ELASTIC", "Ar", 0, 0).replace(" 0\n", " 1e-19\n", 1),
            block.format("EXCITATION", "Ar -> Ar*", 11.5, 11.5),
            block.format("EXCITATION", "Ar -> Ar*", 11.5, 11.5),
            block.format("IONIZATION", "Ar -> Ar+", 15.76, 15.76),
            block.format("ELASTIC", "N2", 0, 0).replace(" 0\n", " 1e-19\n", 1),
            block.format("IONIZATION", "N2 -> N2+", 15.6, 15.6),
        ]
    ).encode()
    digest = chemistry.register_bytes(raw, source="Custom laboratory set", license_name="CC0", version="7")
    key = chemistry.select(digest, [2])
    p = Project(Project.from_template().model.model_dump() | {"chemistry": key})
    report = db.provenance_report(p)
    ids = [s["id"] for s in report["sources"]]
    assert digest + "@7" in ids and "iaa-2023" not in ids
    assert any("indices 2" in a for a in report["assumptions_and_omissions"])
    bib = db.export_citations(p, "bibtex")
    assert "Custom laboratory set" in bib and "zenodo.8192503" not in bib
    whole = db.provenance_report(Project(p.model.model_dump() | {"chemistry": digest}))
    assert whole["physics_digest"] != report["physics_digest"]


def test_r1_reaction_digest():
    project = Project.from_template("icp_sih4_ar")
    original = project.provenance()["physics_digest"]
    for change in (dict(h2_plus_rate_scale=2.), dict(abstraction_rate="de_bleecker"),
                   dict(silyl_sticking=.08), dict(silyl_loss=.27),
                   dict(silyl_non_growth_branch="all_abstraction")):
        assert Project(project.model).set_parameters(**change).provenance()["physics_digest"] != original


def _r1_reports(store, *, branch=False):
    from tempfile import TemporaryDirectory
    from extraordinaryfem import silane
    from validation.phase2b_4c1 import outside

    manifest, raw = silane.synthetic_dataset()
    reports = []
    with TemporaryDirectory(dir=outside()) as folder:
        path = Path(folder) / "external.txt"
        path.write_bytes(raw)
        for version in ("a", "b"):
            item = manifest.model_copy(deep=True, update={"origin": "user_local", "version": version, "source": "https://example.invalid/fixture"})
            if version == "b":
                if branch:
                    channel = next(c for c in item.channels if len(c.branches) == 2)
                    channel.branches[0].probability[1] = .85
                    channel.branches[1].probability[1] = .15
                else:
                    item.source = "https://example.invalid/revised"
                    item.license = "Updated citation"
                    item.channels[0].source = "Updated reference"
            pin = store.register_silane(item, path, retrieved="2020-01-01", bundled_ar=True,
                                        synthetic=True, classes={c.id: "synthetic" for c in item.channels})
            project = Project.from_template("icp_sih4_ar").with_registered_collisions(pin)
            reports.append((pin, project.provenance(store)))
    return reports


def test_r1_branch_digest(store):
    (first, a), (second, b) = _r1_reports(store, branch=True)
    assert first.raw_sha256 == second.raw_sha256 == store.get(db.DEFAULT["SiH4"]).raw_sha256
    assert first.normalized_sha256 != second.normalized_sha256
    assert a["physics_digest"] != b["physics_digest"]


def test_r1_citation_digest(store):
    (first, a), (second, b) = _r1_reports(store)
    assert first.normalized_sha256 == second.normalized_sha256
    assert first.normalized_sha256 == store.get(db.DEFAULT["SiH4"]).normalized_sha256
    assert a["physics_digest"] == b["physics_digest"]
    assert a["bibliographic_digest"] != b["bibliographic_digest"]


def test_resolved_rates_identity():
    model = Project.from_template().with_physics_dataset("N2", db.IAA).model
    a, b = db.rate_key(model), db.rate_key(model)
    assert isinstance(a, db.ResolvedRates)
    assert a == b and hash(a) == hash(b) and len({a, b}) == 1
    assert a.di_rows == {i for i, row in enumerate(a.rows) if row.target == "N2"
                         and row.kind == "IONIZATION" and not row.products}
    assert a.di_rows and any(row.levels for row in a.rows)
    with pytest.raises(ValueError):
        a.rows[0].sigma.setflags(write=True)
    with pytest.raises(TypeError):
        a.policies["N2"] = "raise_total"
    changed = db.rate_key(Project(model).with_channel_override(
        target="N2", binding="ionization", op="scale", scale=.98, **ORIGIN).model)
    assert changed != a and changed.digest != a.digest
    row = a.rows[next(iter(a.di_rows))]
    explicit = db.rate_key(Project(model).with_channel_override(
        target="N2", binding="ionization", op="replace", products={"N2_plus": 1},
        energy_ev=row.energy.tolist(), sigma_m2=row.sigma.tolist(), **ORIGIN).model)
    assert not explicit.di_rows and explicit.digest != a.digest

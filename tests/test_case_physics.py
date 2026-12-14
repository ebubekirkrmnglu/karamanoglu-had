import json

import pytest

from cfd.core.case import CASE_FORMAT_VERSION, Case
from cfd.core.errors import CaseError
from cfd.core.resources import detect_resources, estimate_solver_memory_gb
from cfd.physics.capabilities import check_selection


def make_case():
    c = Case(name="t")
    c.mesh.patches = ["inlet", "outlet", "wall"]
    c.boundary_conditions = {"inlet": {"type": "velocity_inlet", "params": {"velocity_magnitude": 10.0}},
                             "outlet": {"type": "pressure_outlet", "params": {"static_pressure_abs": 101325.0}},
                             "wall": {"type": "wall_noslip", "params": {}}}
    return c


def test_case_roundtrip(tmp_path):
    c = make_case()
    f = str(tmp_path / "c.json")
    c.save(f)
    d = Case.load(f)
    assert d.boundary_conditions == c.boundary_conditions and d.reference.moment_point == (0.0, 0.0, 0.0)
    assert d.format_version == CASE_FORMAT_VERSION


def test_case_version_and_corruption(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"format_version": 999, "name": "x"}))
    with pytest.raises(CaseError):
        Case.load(str(f))
    f.write_text("{not json")
    with pytest.raises(CaseError):
        Case.load(str(f))


def test_case_validation():
    c = make_case()
    assert not [i for i in c.validate() if i.level == "error"]
    del c.boundary_conditions["wall"]
    assert any("wall" in i.message for i in c.validate())
    c.boundary_conditions["wall"] = {"type": "wall_isothermal", "params": {}}
    assert any("wall_temperature" in i.message for i in c.validate())
    c.boundary_conditions["wall"] = {"type": "nonsense", "params": {}}
    assert any("unknown BC type" in i.message for i in c.validate())


def test_capability_matrix_is_honest_and_does_not_alter_selection():
    iss = check_selection(2, "incompressible", "steady", "les")
    assert any("requires a transient" in i.message for i in iss)
    assert any("3-D" in i.message or "2-D" in i.message for i in iss)
    assert check_selection(2, "incompressible", "steady", "spalart_allmaras") == []          # implemented + validated (TMR flat plate)
    assert [i.level for i in check_selection(3, "incompressible", "steady", "spalart_allmaras")] == ["info"]   # runs, not validated
    iss = check_selection(2, "compressible", "steady", "spalart_allmaras")
    assert all(i.level == "warning" for i in iss) and iss      # compressible SA: planned, not implemented
    for m in ("sst_k_omega", "k_omega", "k_epsilon", "rng_k_epsilon", "realizable_k_epsilon"):     # v0.6: implemented + validated in 2-D
        assert check_selection(2, "incompressible", "steady", m) == []
        assert [i.level for i in check_selection(3, "incompressible", "steady", m)] == ["info"]
    iss = check_selection(2, "incompressible", "steady", "transition_sst")
    assert all(i.level == "warning" for i in iss) and iss
    assert check_selection(2, "incompressible", "steady", "laminar") == []
    assert check_selection(3, "incompressible", "steady", "laminar")               # 3-D laminar: still planned
    assert check_selection(2, "compressible", "steady", "laminar")
    assert check_selection(2, "incompressible", "steady", "bogus")[0].level == "error"


def test_resources():
    r = detect_resources()
    assert r.logical_cores >= 1 and r.default_cores >= 1 and r.ram_total_gb > 0
    assert estimate_solver_memory_gb(1_000_000, 3, 5) > estimate_solver_memory_gb(1_000_000, 2, 4)


def test_example_cases_load_and_validate():
    import os
    from cfd.mesh.io import read_mesh
    from cfd.mesh.quality import analyze_mesh
    here = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples")
    for name in ("cavity_re100", "channel_re10", "naca0012_sa_re1e6"):
        c = Case.load(os.path.join(here, name + ".cfdcase.json"))
        m = read_mesh(os.path.join(here, c.mesh.path))
        assert not [i for i in c.validate([p.name for p in m.patches]) if i.level == "error"]
        assert analyze_mesh(m).ok

"""The measuring and sizing commands, from argument to exit code.

Each runs for minutes to hours on a real card, so what is pinned here is what
they decide before and after the card: which model file is measured, what a
person is told when one cannot be, and which exit code says so.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from omnitensor import probe_cli
from omnitensor.benchmark import bench_cli, prompt_trial
from omnitensor.benchmark.vulkan_devices import DeviceError, VulkanDevice
from omnitensor.fit import DeviceMemory
from omnitensor.gguf import GgufError, ModelShape
from omnitensor.model_library import MODEL_LIBRARY_VARIABLE, ModelLibraryError

DEVICE = VulkanDevice(
    index=1, name="AMD Radeon RX 6600 XT", integrated=False, device_id="gpu-renderD128"
)
GIB = 1024**3
SHAPE = ModelShape("Small", "qwen3", 2 * GIB, 36 * 8 * (128 + 128))
CARD = DeviceMemory("gpu-renderD128", 8 * GIB, 0, 45 * GIB, 0, "samsung")


def tally(correct=1, total=1, failures=None):
    return types.SimpleNamespace(
        correct=correct,
        total=total,
        accuracy=correct / total,
        rule_score=1.0,
        failures=lambda: failures or {},
    )


def run(failures=None):
    return types.SimpleNamespace(tally=tally(failures=failures), seconds_per_case=1.5)


class Said(list):
    def __call__(self, message: str) -> None:
        self.append(message)


class TestFitNote:
    def test_an_unreadable_model_is_said_and_not_measured(self, monkeypatch, tmp_path):
        def unreadable(path):
            raise GgufError("not a GGUF")

        monkeypatch.setattr(bench_cli, "read_shape", unreadable)
        said = Said()

        assert bench_cli.fit_note("m", tmp_path / "m.gguf", DEVICE, said) is False
        assert said == ["cannot read m: not a GGUF"]

    def test_an_unidentifiable_card_is_measured_anyway(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bench_cli, "read_shape", lambda path: SHAPE)
        monkeypatch.setattr(bench_cli, "device_memory", lambda: ())
        said = Said()

        assert bench_cli.fit_note("m", tmp_path / "m.gguf", DEVICE, said) is True
        assert "proceeding anyway" in said[0]

    def test_the_estimate_is_said_against_the_matching_card(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bench_cli, "read_shape", lambda path: SHAPE)
        monkeypatch.setattr(bench_cli, "device_memory", lambda: (CARD,))
        said = Said()

        assert bench_cli.fit_note("m", tmp_path / "m.gguf", DEVICE, said) is True
        assert "gpu-renderD128" in said[0]
        assert "expected to fit" in said[0]


class TestMeasure:
    def options(self, tmp_path, said, library=None):
        return {
            "device": DEVICE,
            "artifact_root": tmp_path / "store",
            "libraries": (library,) if library is not None else (),
            "case_root": tmp_path / "cases",
            "result_root": tmp_path / "results",
            "lease_root": tmp_path / "leases",
            "say": said,
        }

    def test_a_model_found_nowhere_is_said_and_the_next_one_measured(self, monkeypatch, tmp_path):
        weights = tmp_path / "store/present/1.0.0/model.gguf"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"gguf")
        monkeypatch.setattr(bench_cli, "read_shape", lambda path: SHAPE)
        monkeypatch.setattr(bench_cli, "fit_note", lambda *args: True)
        measured = []

        def run_model(model_id, path, workloads, **options):
            measured.append((model_id, path))
            return ("a run",)

        monkeypatch.setattr(bench_cli, "run_model", run_model)
        monkeypatch.setattr(bench_cli, "write_results", lambda runs, root: root / "r.json")
        said = Said()

        runs = bench_cli.measure(["absent", "present"], ["w"], **self.options(tmp_path, said))

        assert runs == ["a run"]
        assert measured == [("present", weights)]
        assert said[0].startswith("cannot measure absent:")

    def test_omni_0672_each_completed_workload_survives_later_failure(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bench_cli, "model_path", lambda *args: tmp_path / "model.gguf")
        monkeypatch.setattr(bench_cli, "fit_note", lambda *args: True)
        checkpoints = []

        def trial(_model, _path, workloads, **_options):
            for workload in workloads:
                if workload == "broken":
                    assert checkpoints == [("first",)]
                    raise RuntimeError("device unavailable")
            return tuple(workloads)

        def checkpoint(runs, root):
            checkpoints.append(tuple(runs))
            return root / "benchmark.md"

        monkeypatch.setattr(bench_cli, "run_model", trial)
        monkeypatch.setattr(bench_cli, "write_results", checkpoint)
        said = Said()
        runs = bench_cli.measure(
            ["model"], ["first", "broken", "last"], **self.options(tmp_path, said)
        )
        assert runs == ["first", "last"]
        assert checkpoints == [("first",), ("first", "last")]
        assert any("device unavailable" in message for message in said)

    def test_a_library_model_with_other_bytes_is_said_not_measured(self, monkeypatch, tmp_path):
        def wrong(*args, **kwargs):
            raise ModelLibraryError("m: M.gguf does not have the pinned sha256")

        monkeypatch.setattr(bench_cli, "model_path", wrong)
        said = Said()

        assert bench_cli.measure(["m"], ["w"], **self.options(tmp_path, said, tmp_path)) == []
        assert said == ["cannot measure m: m: M.gguf does not have the pinned sha256"]

    def test_a_model_that_fails_while_measured_is_a_result_not_the_end(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bench_cli, "model_path", lambda *args: tmp_path / "m.gguf")
        monkeypatch.setattr(bench_cli, "fit_note", lambda *args: True)

        def broken(*args, **kwargs):
            raise RuntimeError("the card went away")

        monkeypatch.setattr(bench_cli, "run_model", broken)
        said = Said()

        assert bench_cli.measure(["m"], ["w"], **self.options(tmp_path, said)) == []
        assert json.loads((tmp_path / "results/benchmark.json").read_text())["runs"] == []
        assert "m/w could not be measured: RuntimeError: the card went away" in said

    def test_an_unreadable_model_is_not_loaded(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bench_cli, "model_path", lambda *args: tmp_path / "m.gguf")
        monkeypatch.setattr(bench_cli, "fit_note", lambda *args: False)
        monkeypatch.setattr(bench_cli, "run_model", pytest.fail)

        assert bench_cli.measure(["m"], ["w"], **self.options(tmp_path, Said())) == []


class TestBenchMain:
    def test_listing_devices_measures_nothing(self, monkeypatch, capsys):
        monkeypatch.setattr(bench_cli, "listing", lambda: ("gpu-renderD128 (AMD GPU): RX 6600 XT",))
        monkeypatch.setattr(bench_cli, "chosen", pytest.fail)

        assert bench_cli.main(["--list-devices"]) == 0
        assert "RX 6600 XT" in capsys.readouterr().out

    def test_listing_no_card_is_a_failure(self, monkeypatch):
        monkeypatch.setattr(bench_cli, "listing", tuple)

        assert bench_cli.main(["--list-devices"]) == 1

    def test_a_card_that_is_not_there_is_refused(self, monkeypatch):
        asked = []

        def refuse(named):
            asked.append(named)
            raise DeviceError("no such card")

        monkeypatch.setattr(bench_cli, "chosen", refuse)

        assert bench_cli.main(["--device", "gpu-renderD140"]) == 1
        assert asked == ["gpu-renderD140"]

    def test_with_no_card_named_the_shared_rule_chooses(self, monkeypatch, capsys):
        asked = []
        monkeypatch.setattr(bench_cli, "chosen", lambda named: asked.append(named) or DEVICE)
        monkeypatch.setattr(bench_cli, "measure", lambda *args, **options: [])

        bench_cli.main(["--workloads", "w"])

        assert asked == [None]
        assert "measuring on gpu-renderD128" in capsys.readouterr().out

    @pytest.mark.parametrize(("runs", "code"), [([], 1), (["a run"], 0)])
    def test_the_library_reaches_the_measurement_and_the_code_says_if_anything_ran(
        self, monkeypatch, tmp_path, runs, code
    ):
        monkeypatch.setenv(MODEL_LIBRARY_VARIABLE, str(tmp_path / "library"))
        monkeypatch.setattr(bench_cli, "chosen", lambda named: DEVICE)
        received = {}

        def measure(models, workloads, **options):
            received.update(options, models=models, workloads=workloads)
            return runs

        monkeypatch.setattr(bench_cli, "measure", measure)

        assert (
            bench_cli.main(
                ["--models", "a,b", "--workloads", "w", "--cases", str(tmp_path / "cases")]
            )
            == code
        )
        assert received["libraries"] == (tmp_path / "library",)
        assert received["models"] == ["a", "b"]


class TestProbeMain:
    def test_a_machine_with_no_measurable_card_says_so(self, monkeypatch, capsys):
        monkeypatch.setattr(probe_cli, "device_memory", lambda: ())

        assert probe_cli.main([]) == 1
        assert "No render node" in capsys.readouterr().out

    def test_nothing_to_size_says_where_it_looked(self, monkeypatch, tmp_path, capsys):
        monkeypatch.delenv(MODEL_LIBRARY_VARIABLE, raising=False)
        monkeypatch.setattr(probe_cli, "device_memory", lambda: (CARD,))

        assert probe_cli.main(["--artifacts", str(tmp_path)]) == 1
        assert str(tmp_path) in capsys.readouterr().out

    def test_a_library_that_is_not_there_is_said(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(probe_cli, "device_memory", lambda: (CARD,))

        code = probe_cli.main(
            ["--artifacts", str(tmp_path), "--library", str(tmp_path / "nowhere")]
        )

        assert code == 1
        assert "not a directory" in capsys.readouterr().out

    def test_library_models_are_sized_beside_installed_ones(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(probe_cli, "device_memory", lambda: (CARD,))
        monkeypatch.setattr(probe_cli, "artifacts", lambda root: (("installed", SHAPE),))
        monkeypatch.setattr(
            probe_cli, "library_artifacts", lambda library: (("from-library", SHAPE),)
        )

        assert probe_cli.main(["--library", str(tmp_path)]) == 0
        out = capsys.readouterr().out
        assert "installed" in out
        assert "from-library" in out

    def test_an_unreadable_library_file_is_passed_over(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            probe_cli, "library_models", lambda libraries, catalogues: (("m", tmp_path / "m"),)
        )

        assert probe_cli.library_artifacts((tmp_path,)) == ()


class TestPromptTrialMain:
    @pytest.fixture
    def shipped(self, monkeypatch):
        from omnitensor.plugins.event_workload import event_generation_task

        monkeypatch.setattr(
            prompt_trial, "tasks", lambda: {"event-extraction": event_generation_task}
        )
        monkeypatch.setattr(prompt_trial, "chosen", lambda named: DEVICE)

    def test_a_workload_no_provider_runs_is_refused(self, monkeypatch):
        monkeypatch.setattr(prompt_trial, "tasks", dict)

        assert prompt_trial.main(["--workload", "nothing"]) == 1

    def test_an_unreadable_variant_is_refused(self, shipped, tmp_path):
        assert (
            prompt_trial.main(
                ["--workload", "event-extraction", "--variant", str(tmp_path / "none.json")]
            )
            == 1
        )

    def test_a_variant_that_changes_nothing_is_refused(self, shipped, tmp_path):
        variant = tmp_path / "same.json"
        variant.write_text('{"name": "same"}', encoding="utf-8")

        assert prompt_trial.main(["--workload", "event-extraction", "--variant", str(variant)]) == 1

    def test_a_card_that_is_not_there_is_refused(self, shipped, monkeypatch):
        def refuse(named):
            raise DeviceError("no such card")

        monkeypatch.setattr(prompt_trial, "chosen", refuse)

        assert prompt_trial.main(["--workload", "event-extraction"]) == 1

    def test_the_library_reaches_the_trial(self, shipped, monkeypatch, tmp_path, capsys):
        variant = tmp_path / "terse.json"
        variant.write_text('{"name": "terse", "system": "Be terse."}', encoding="utf-8")
        received = {}

        def trial(workload, task, **options):
            received.update(options)
            return run(failures={"date": 1})

        monkeypatch.setattr(prompt_trial, "trial", trial)

        code = prompt_trial.main(
            [
                "--workload",
                "event-extraction",
                "--variant",
                str(variant),
                "--library",
                str(tmp_path / "library"),
            ]
        )

        assert code == 0
        assert received["libraries"] == (tmp_path / "library",)
        assert "what failed" in capsys.readouterr().out


def test_a_variant_file_must_be_a_json_object(tmp_path):
    path = tmp_path / "variant.json"
    for content, reason in (
        (b"[]", "not an object"),
        (b"{", "not JSON"),
        (b'{"temperature": 0}', "does not apply"),
        (b" " * (prompt_trial.MAX_VARIANT_BYTES + 1), "oversized"),
    ):
        path.write_bytes(content)
        with pytest.raises(prompt_trial.VariantError, match=reason):
            prompt_trial.load_variant(Path(path))


def test_decode_observations_count_only_new_native_chunks_and_hide_content():
    import asyncio
    from types import SimpleNamespace

    lines = []
    progress = bench_cli.DecodeProgress(lines.append)

    async def send():
        for case, fraction in [
            ("first", 0.15),
            ("first", 0.5),
            ("first", 0.5),
            ("first", 0.95),
            ("second", 0.5),
        ]:
            await progress.report(
                SimpleNamespace(
                    job_id=case, stage="native-generation", fraction=fraction, detail="private text"
                )
            )

    asyncio.run(send())
    assert lines == [
        "  first: 1 streamed decode observation(s)",
        "  first: 2 streamed decode observation(s)",
        "  second: 1 streamed decode observation(s)",
    ]

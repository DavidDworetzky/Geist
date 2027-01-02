"""Process lifecycle tests for the private llama-server supervisor."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from agents.architectures.llama_devices import (
    LlamaDevice,
    LlamaDeviceInventory,
    LlamaDeviceService,
    llama_server_filename,
)
from agents.architectures.llama_server_process import (
    LlamaServerManager,
    default_llama_runtime_root,
    llama_server_runtime_available,
)
from agents.architectures.llama_server_process_posix import process_options as posix_options
from agents.architectures.llama_server_process_windows import process_options as windows_options
from agents.model_load_errors import ModelMemoryError


class FakeProcess:
    def __init__(self, args):
        self.args = args
        self.pid = 99_999_999
        self.returncode = None
        self.stdout = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def _runtime_tree(tmp_path: Path) -> Path:
    root = tmp_path / "runtime"
    executable = "llama-server.exe" if os.name == "nt" else "llama-server"
    for backend in ("cpu", "vulkan"):
        directory = root / backend
        directory.mkdir(parents=True)
        server = directory / executable
        server.write_bytes(b"binary")
        server.chmod(0o755)
    return root


class StaticDeviceService:
    def __init__(self, *, device_count: int = 1, error: str | None = None):
        self.refresh_requests = []
        self.resolve_requests = []
        self.error = error
        self.devices = tuple(
            LlamaDevice(
                id=f"gpu-{index}",
                runtime_id=f"Vulkan{index}",
                name=f"Discrete GPU {index}",
                total_memory_mib=8192 + index,
                free_memory_mib=4096 + index,
                kind="discrete",
                recommended=index == 0,
            )
            for index in range(device_count)
        )

    def inventory(self, *, refresh=False, allow_in_progress=False):
        self.refresh_requests.append((refresh, allow_in_progress))
        return LlamaDeviceInventory(
            available=True,
            managed_by_environment=False,
            forced_backend=None,
            devices=self.devices,
            recommended_backend="gpu" if self.devices else "cpu",
            recommended_device_ids=(self.devices[0].id,) if self.devices else (),
            reason="test inventory",
            error=self.error,
            selection_detection_error=self.error,
        )

    def resolve_runtime_ids(self, device_ids):
        self.resolve_requests.append(tuple(device_ids))
        by_id = {device.id: device.runtime_id for device in self.devices}
        missing = [device_id for device_id in device_ids if device_id not in by_id]
        if missing:
            raise ValueError("unavailable")
        return tuple(by_id[device_id] for device_id in device_ids)


@pytest.mark.parametrize(
    ("failures", "spill", "expected", "pair_first", "layers"),
    [
        (*case, False, None)
        for case in [
            ([], True, [("Vulkan0", "999")]),
            (["ErrorOutOfDeviceMemory"], False, [("Vulkan0", "999"), ("Vulkan0,Vulkan1", "999")]),
            (
                ["ErrorOutOfDeviceMemory"] * 2,
                True,
                [("Vulkan0", "999"), ("Vulkan0,Vulkan1", "999"), ("Vulkan0,Vulkan1", "auto")],
            ),
            (["std::bad_alloc"], False, [("Vulkan0", "999")]),
            (
                ["ErrorOutOfDeviceMemory", "unsupported device pair"],
                False,
                [("Vulkan0", "999"), ("Vulkan0,Vulkan1", "999")],
            ),
            (
                ["ErrorOutOfDeviceMemory"] * 2,
                False,
                [("Vulkan0", "999"), ("Vulkan0,Vulkan1", "999")],
            ),
        ]
    ]
    + [
        (
            ["ErrorOutOfDeviceMemory"],
            False,
            [("Vulkan0,Vulkan1", "999"), ("Vulkan0", "999")],
            True,
            None,
        ),
        (
            ["ErrorOutOfDeviceMemory"] * 2,
            True,
            [("Vulkan0,Vulkan1", "999"), ("Vulkan0,Vulkan1", "auto"), ("Vulkan0", "auto")],
            True,
            None,
        ),
        (["ErrorOutOfDeviceMemory"], False, [("Vulkan0", "12")], False, "12"),
    ],
)
def test_auto_placement_order(tmp_path, monkeypatch, failures, spill, expected, pair_first, layers):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.touch()
    launches = []
    environment = {"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)}
    if layers:
        environment["GEIST_LLAMA_GPU_LAYERS"] = layers
        monkeypatch.setattr(
            "agents.architectures.llama_server_process._fits_gpu_memory",
            lambda *_: pytest.fail("layer override must bypass estimation"),
        )
    elif pair_first:
        monkeypatch.setattr(
            "agents.architectures.llama_server_process._fits_gpu_memory",
            lambda _exe, _model, devices, _env: len(devices) == 2,
        )

    def factory(args, **_options):
        launches.append((args[args.index("--device") + 1], args[args.index("--n-gpu-layers") + 1]))
        process = FakeProcess(args)
        if len(launches) <= len(failures):
            process.stdout = io.StringIO(failures[len(launches) - 1])
            process.returncode = 1
        return process

    def health(_url, _key, process, _timeout):
        if process.poll() is not None:
            raise RuntimeError("startup failed")

    manager = LlamaServerManager(
        environment=environment,
        device_service=StaticDeviceService(device_count=2),
        process_factory=factory,
        health_probe=health,
    )
    try:
        if len(expected) == len(failures):
            with pytest.raises(ModelMemoryError):
                manager.start(model, "model", allow_system_ram=spill)
        else:
            connection = manager.start(model, "model", allow_system_ram=spill)
            assert connection.model_specific_placement
            assert manager.start(model, "model", allow_system_ram=spill) is connection
        assert launches == expected
    finally:
        manager.stop()


@pytest.mark.parametrize(
    ("single", "pair", "expected"),
    [
        # Captured stdout from Pitchblend b10068 (571d0d540), Qwen3-4B-Q4_K_M,
        # RTX 3080 Laptop, --ctx-size 8192 --n-gpu-layers 999 --fit-print on.
        (
            "Vulkan0 2375 1152 301 \nHost 304 0 18 \n",
            "Vulkan0 1000 512 24\nVulkan1 1000 513 24",
            "Vulkan0,Vulkan1",
        ),
        ("Vulkan0 2000 1024 48", "", "Vulkan0"),
        ("Vulkan0 2000 1025 48", "Vulkan0 1000 512 24\nVulkan1 1000 513 24", "Vulkan0,Vulkan1"),
        ("Vulkan0 2000 1025 48", "Vulkan0 1000 512 24\nVulkan1 3900 513 24", "Vulkan0"),
        ("Vulkan0 2000 1025 48", "Vulkan0 1000 512 24", "Vulkan0"),
        ("invalid", "", "Vulkan0"),
    ],
)
def test_auto_fit_checks_context_compute_and_headroom_per_card(
    tmp_path, monkeypatch, single, pair, expected
):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.touch()
    estimator = (runtime / "vulkan" / llama_server_filename()).with_stem("llama-fit-params")
    estimator.touch()

    def estimate(args, **kwargs):
        assert args[0] == str(estimator)
        assert args[args.index("--ctx-size") + 1] == "8192"
        assert kwargs["stdin"] is subprocess.DEVNULL
        output = pair if args[args.index("--device") + 1] == "Vulkan0,Vulkan1" else single
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setattr(subprocess, "run", estimate)
    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime), "GEIST_LLAMA_CONTEXT_SIZE": "8192"},
        device_service=StaticDeviceService(device_count=2),
        process_factory=lambda a, **kw: FakeProcess(a),
        health_probe=lambda *_: None,
    )
    try:
        selection = manager.start(model, "model").device_ids
        assert selection == (("gpu-0", "gpu-1") if "," in expected else ("gpu-0",))
    finally:
        manager.stop()


@pytest.mark.parametrize("refresh_delay", [0, 3])
def test_auto_switch_discards_free_memory_sampled_with_previous_model_loaded(
    tmp_path, monkeypatch, refresh_delay
):
    runtime = _runtime_tree(tmp_path)
    (runtime / "vulkan" / llama_server_filename()).with_stem("llama-fit-params").touch()
    model = tmp_path / "model.gguf"
    model.touch()
    now = [100.0]
    processes = []
    free_samples = []

    def probe(*_args, **_kwargs):
        loaded = processes and processes[-1].poll() is None
        free = 2500 if loaded else 6000
        return subprocess.CompletedProcess(
            [],
            0,
            stdout=(
                f"Vulkan0: NVIDIA RTX 4090 (8000 MiB, {free} MiB free)\n"
                "Vulkan1: NVIDIA RTX 4080 (8000 MiB, 2000 MiB free)"
            ),
            stderr="",
        )

    def estimate(_exe, _model, devices, _env):
        free_samples.append(devices[0].free_memory_mib)
        return devices[0].free_memory_mib >= 4000 or len(devices) == 2

    def factory(args, **_kwargs):
        processes.append(FakeProcess(args))
        return processes[-1]

    monkeypatch.setattr("agents.architectures.llama_server_process._fits_gpu_memory", estimate)
    environment = {"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)}
    service = LlamaDeviceService(
        environment=environment, command_runner=probe, clock=lambda: now[0]
    )
    manager = LlamaServerManager(
        environment=environment,
        process_factory=factory,
        device_service=service,
        health_probe=lambda *_: None,
    )
    try:
        manager.start(model, "first")
        now[0] += 3
        assert service.inventory(refresh=True).devices[0].free_memory_mib == 2500
        now[0] += refresh_delay
        manager.start(model, "second")
        assert processes[0].terminated
        assert processes[-1].args[processes[-1].args.index("--device") + 1] == "Vulkan0"
        assert free_samples == ([6000, 6000] if refresh_delay else [6000])
    finally:
        manager.stop()


def test_auto_single_gpu_switch_skips_forced_inventory_refresh(tmp_path):
    runtime = _runtime_tree(tmp_path)
    (runtime / "vulkan" / llama_server_filename()).with_stem("llama-fit-params").touch()
    model = tmp_path / "model.gguf"
    model.touch()
    now = [100.0]
    probe_calls = 0

    def probe(*_args, **_kwargs):
        nonlocal probe_calls
        probe_calls += 1
        return subprocess.CompletedProcess(
            [],
            0,
            stdout="Vulkan0: NVIDIA RTX 4090 (24564 MiB, 22000 MiB free)",
            stderr="",
        )

    environment = {"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)}
    service = LlamaDeviceService(
        environment=environment, command_runner=probe, clock=lambda: now[0]
    )
    manager = LlamaServerManager(
        environment=environment,
        process_factory=lambda args, **_kwargs: FakeProcess(args),
        device_service=service,
        health_probe=lambda *_: None,
    )
    try:
        manager.start(model, "first")
        now[0] += 5
        manager.start(model, "second")
        assert probe_calls == 1
    finally:
        manager.stop()


def test_default_runtime_root_uses_geist_home_sibling(tmp_path: Path) -> None:
    assert default_llama_runtime_root({"GEIST_HOME": str(tmp_path / "geist")}) == (
        tmp_path / "geist-runtime" / "llama.cpp"
    )


def test_system_ram_opt_in_changes_loading_policy_and_invalidates_reuse(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []

    def factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=factory,
        health_probe=lambda *_: None,
        device_service=StaticDeviceService(),
    )
    try:
        first = manager.start(model, "test/model", backend="gpu", device_ids=["gpu-0"])
        assert calls[-1].args[calls[-1].args.index("--n-gpu-layers") + 1] == "999"
        second = manager.start(
            model, "test/model", backend="gpu", device_ids=["gpu-0"], allow_system_ram=True
        )
        assert calls[0].terminated
        assert second is not first
        assert calls[-1].args[calls[-1].args.index("--n-gpu-layers") + 1] == "auto"
        assert (
            manager.start(
                model, "test/model", backend="gpu", device_ids=["gpu-0"], allow_system_ram=True
            )
            is second
        )
        manager.start(model, "test/model", backend="gpu", device_ids=["gpu-0"])
        assert len(calls) == 3
        assert calls[1].terminated
    finally:
        manager.stop()


@pytest.mark.parametrize(
    ("output", "code"),
    [
        ("ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory", "gpu_memory"),
        ("std::bad_alloc", "system_memory"),
        ("error loading model: unknown model architecture", None),
    ],
)
def test_startup_reports_confirmed_memory_failures_without_raw_log_details(tmp_path, output, code):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")

    def factory(args, **_options):
        process = FakeProcess(args)
        process.stdout = io.StringIO(output + "\n")
        process.returncode = 1
        return process

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=factory,
        device_service=StaticDeviceService(),
    )
    with pytest.raises(RuntimeError) as caught:
        manager.start(model, "test/model", backend="gpu", device_ids=["gpu-0"])
    if code:
        assert isinstance(caught.value, ModelMemoryError)
        assert caught.value.code == code
        assert output not in str(caught.value)
        if code == "gpu_memory":
            assert "Allow system RAM" in str(caught.value)
    else:
        assert not isinstance(caught.value, ModelMemoryError)
        assert "exited with code 1" in str(caught.value)


@pytest.mark.parametrize(
    "allow, layers", [(True, None), (False, "auto"), (False, "12"), (False, "999")]
)
def test_memory_error_does_not_offer_ineffective_or_enabled_offload_setting(
    tmp_path, allow, layers
):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")

    def factory(args, **_options):
        process = FakeProcess(args)
        process.stdout = io.StringIO("ErrorOutOfDeviceMemory\n")
        process.returncode = 1
        return process

    environment = {"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)}
    if layers is not None:
        environment["GEIST_LLAMA_GPU_LAYERS"] = layers
    manager = LlamaServerManager(
        environment=environment,
        process_factory=factory,
        device_service=StaticDeviceService(),
    )
    with pytest.raises(ModelMemoryError) as caught:
        manager.start(
            model, "test/model", backend="gpu", device_ids=["gpu-0"], allow_system_ram=allow
        )
    assert not caught.value.can_offload_to_system_ram
    assert "Allow system RAM" not in str(caught.value)


def test_explicit_runtime_root_overrides_packaged_default(tmp_path: Path) -> None:
    configured = tmp_path / "operator-runtime"

    assert (
        default_llama_runtime_root(
            {
                "GEIST_HOME": str(tmp_path / "geist"),
                "GEIST_LLAMA_RUNTIME_ROOT": str(configured),
            }
        )
        == configured
    )


def test_frozen_runtime_defaults_beside_the_application(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "geist" / "geist"))

    assert default_llama_runtime_root({"GEIST_HOME": "/ignored"}) == (
        tmp_path / "geist" / "runtimes" / "llama.cpp"
    )


def test_runtime_availability_requires_an_executable_server(tmp_path: Path) -> None:
    runtime = _runtime_tree(tmp_path)
    server = runtime / "cpu" / ("llama-server.exe" if os.name == "nt" else "llama-server")

    assert llama_server_runtime_available(
        {
            "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
            "GEIST_LLAMA_ACCELERATION": "cpu",
        }
    )

    if os.name != "nt":
        server.chmod(0o644)
        assert not llama_server_runtime_available(
            {
                "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
                "GEIST_LLAMA_ACCELERATION": "cpu",
            }
        )


def test_manager_uses_packaged_default_runtime(tmp_path: Path) -> None:
    packaged_root = tmp_path / "geist-runtime" / "llama.cpp"
    runtime = _runtime_tree(tmp_path)
    packaged_root.parent.mkdir()
    runtime.rename(packaged_root)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    manager = LlamaServerManager(
        environment={
            "GEIST_HOME": str(tmp_path / "geist"),
            "GEIST_LLAMA_ACCELERATION": "cpu",
        },
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
    )

    connection = manager.start(model, "test/model")

    executable = "llama-server.exe" if os.name == "nt" else "llama-server"
    assert connection.backend == "cpu"
    assert calls[0].args[0] == str(packaged_root / "cpu" / executable)
    manager.stop()


def test_platform_process_options_are_isolated() -> None:
    class WindowsSubprocess:
        CREATE_NEW_PROCESS_GROUP = 0x200
        CREATE_NO_WINDOW = 0x8000000

    assert posix_options() == {"start_new_session": True}
    assert windows_options(WindowsSubprocess) == {"creationflags": 0x8000200}


def test_device_inventory_forwards_refresh_to_service() -> None:
    device_service = StaticDeviceService()
    manager = LlamaServerManager(environment={}, device_service=device_service)

    inventory = manager.device_inventory(refresh=True)

    assert inventory["recommended_backend"] == "gpu"
    assert device_service.refresh_requests == [(True, True)]


def test_auto_prefers_vulkan_and_uses_private_authenticated_flags(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []
    probes = []

    def process_factory(args, **options):
        calls.append((args, options))
        return FakeProcess(args)

    def health_probe(base_url, api_key, process, timeout):
        probes.append((base_url, api_key, process, timeout))

    device_service = StaticDeviceService()
    manager = LlamaServerManager(
        environment={
            "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
            "GEIST_LLAMA_ACCELERATION": "auto",
        },
        process_factory=process_factory,
        health_probe=health_probe,
        port_factory=lambda: 43123,
        device_service=device_service,
    )

    connection = manager.start(model, "test/model")
    args, options = calls[0]

    assert connection.backend == "vulkan"
    executable = "llama-server.exe" if os.name == "nt" else "llama-server"
    assert args[0] == str(runtime / "vulkan" / executable)
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "43123"
    assert "--api-key" in args
    assert "--no-webui" in args
    assert "--jinja" in args
    assert args[args.index("--ctx-size") + 1] == "32768"
    assert args[args.index("--n-gpu-layers") + 1] == "999"
    assert options["cwd"] == str(runtime / "vulkan")
    assert options["shell"] is False
    if os.name == "nt":
        assert options["creationflags"]
    else:
        assert options["start_new_session"] is True
    assert probes[0][0] == "http://127.0.0.1:43123"
    assert device_service.refresh_requests == [(False, False)]
    assert device_service.resolve_requests == []
    assert manager.public_status()["status"] == "ready"
    manager.stop()


def test_auto_start_waits_for_discovery_while_http_returns_progress(
    tmp_path: Path,
) -> None:
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    probe_entered = threading.Event()
    release_probe = threading.Event()
    runtime_inventory_entered = threading.Event()
    process_started = threading.Event()

    def probe(*_args, **_kwargs):
        probe_entered.set()
        assert release_probe.wait(timeout=3)
        return subprocess.CompletedProcess(
            [],
            0,
            stdout="Available devices:\n  Vulkan0: NVIDIA RTX 4090\n",
            stderr="",
        )

    class ObservedDeviceService(LlamaDeviceService):
        def inventory(
            self,
            *,
            refresh: bool = False,
            allow_in_progress: bool = False,
        ) -> LlamaDeviceInventory:
            if not allow_in_progress:
                runtime_inventory_entered.set()
            return super().inventory(
                refresh=refresh,
                allow_in_progress=allow_in_progress,
            )

    device_service = ObservedDeviceService(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        command_runner=probe,
    )
    http_results: list[LlamaDeviceInventory] = []
    http_errors: list[BaseException] = []

    def fetch_http_inventory() -> None:
        try:
            http_results.append(device_service.inventory(allow_in_progress=True))
        except BaseException as error:  # pragma: no cover - asserted below
            http_errors.append(error)

    http_thread = threading.Thread(target=fetch_http_inventory)
    http_thread.start()
    assert probe_entered.wait(timeout=2)
    http_thread.join(timeout=0.5)
    assert not http_thread.is_alive()

    processes = []

    def process_factory(args, **_options):
        process_started.set()
        process = FakeProcess(args)
        processes.append(process)
        return process

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
        device_service=device_service,
    )
    connections = []
    start_errors: list[BaseException] = []

    def start_runtime() -> None:
        try:
            connections.append(manager.start(model, "test/model"))
        except BaseException as error:  # pragma: no cover - asserted below
            start_errors.append(error)

    starter = threading.Thread(target=start_runtime)
    starter.start()
    assert runtime_inventory_entered.wait(timeout=2)
    assert process_started.wait(timeout=0.1) is False

    release_probe.set()
    http_thread.join(timeout=2)
    starter.join(timeout=2)

    assert not http_thread.is_alive()
    assert not starter.is_alive()
    assert http_errors == []
    assert start_errors == []
    assert len(http_results) == 1
    assert http_results[0].discovery_in_progress is True
    assert device_service.inventory(allow_in_progress=True).recommended_backend == "gpu"
    assert len(connections) == 1
    assert connections[0].backend == "vulkan"
    assert len(processes) == 1
    manager.stop()


@pytest.mark.parametrize(
    ("discovery_error", "expected_detection_error"),
    [("Vulkan loader unavailable", "Vulkan loader unavailable"), (None, None)],
)
def test_auto_cpu_carries_exact_inventory_error_provenance(
    tmp_path: Path,
    discovery_error: str | None,
    expected_detection_error: str | None,
) -> None:
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    device_service = StaticDeviceService(device_count=0, error=discovery_error)
    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=lambda args, **_options: FakeProcess(args),
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
        device_service=device_service,
    )

    connection = manager.start(model, "test/model")

    assert connection.backend == "cpu"
    assert connection.selection_backend == "auto"
    assert connection.selection_device_ids == ()
    assert connection.detection_error == expected_detection_error
    assert device_service.refresh_requests == [(False, False)]
    assert device_service.resolve_requests == []
    manager.stop()


def test_auto_falls_back_to_cpu_when_vulkan_fails_health(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    def health_probe(_base_url, _api_key, process, _timeout):
        if "vulkan" in process.args[0]:
            raise TimeoutError("driver unavailable")

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=process_factory,
        health_probe=health_probe,
        port_factory=iter((43123, 43124)).__next__,
        device_service=StaticDeviceService(),
    )

    connection = manager.start(model, "test/model")

    assert connection.backend == "cpu"
    assert connection.device_ids == ()
    assert connection.selection_backend == "auto"
    assert connection.selection_device_ids == ()
    assert connection.detection_error == "driver unavailable"
    assert calls[0].terminated is True
    executable = "llama-server.exe" if os.name == "nt" else "llama-server"
    assert calls[1].args[0] == str(runtime / "cpu" / executable)
    manager.stop()


def test_auto_cpu_missing_vulkan_diagnostic_is_not_selection_pending(
    tmp_path: Path,
) -> None:
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    (runtime / "vulkan" / llama_server_filename()).unlink()
    environment = {"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)}
    device_service = LlamaDeviceService(environment=environment)
    inventory = device_service.inventory()
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    manager = LlamaServerManager(
        environment=environment,
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
        device_service=device_service,
    )

    connection = manager.start(model, "test/model")

    assert inventory.error == "The Vulkan llama-server executable is unavailable"
    assert inventory.selection_detection_error is None
    assert connection.backend == "cpu"
    assert connection.selection_backend == "auto"
    assert connection.detection_error is None
    assert len(calls) == 1
    manager.stop()


def test_auto_cached_gpu_recommendation_carries_missing_vulkan_error_to_cpu(
    tmp_path: Path,
) -> None:
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    environment = {"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)}
    device_service = LlamaDeviceService(
        environment=environment,
        command_runner=lambda *_args, **_kwargs: subprocess.CompletedProcess(
            [],
            0,
            stdout="Available devices:\n  Vulkan0: NVIDIA RTX 4090\n",
            stderr="",
        ),
    )
    cached_inventory = device_service.inventory()
    assert cached_inventory.recommended_backend == "gpu"

    vulkan_executable = runtime / "vulkan" / llama_server_filename()
    vulkan_executable.unlink()
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    manager = LlamaServerManager(
        environment=environment,
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
        device_service=device_service,
    )

    connection = manager.start(model, "test/model")

    expected_error = f"llama-server executable does not exist: {vulkan_executable}"
    assert connection.backend == "cpu"
    assert connection.device_ids == ()
    assert connection.selection_backend == "auto"
    assert connection.selection_device_ids == ()
    assert connection.detection_error == expected_error
    assert device_service.inventory() is cached_inventory
    assert len(calls) == 1
    assert Path(calls[0].args[0]).parent.name == "cpu"
    manager.stop()


def test_explicit_cpu_starts_without_gpu_flags_and_reuses_same_runtime(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
        device_service=StaticDeviceService(),
    )

    first = manager.start(model, "test/model", backend="cpu")
    second = manager.start(
        model,
        "test/model",
        backend="cpu",
        device_ids=("ignored-for-cpu",),
    )

    assert first is second
    assert first.backend == "cpu"
    assert first.selection_backend == "cpu"
    assert first.selection_device_ids == ()
    assert first.detection_error is None
    assert len(calls) == 1
    assert "--device" not in calls[0].args
    assert "--n-gpu-layers" not in calls[0].args
    manager.stop()


def test_vision_projector_is_explicit_and_part_of_server_identity(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFmodel")
    projector = tmp_path / "projector.gguf"
    projector.write_bytes(b"GGUFvision")
    calls = []

    def process_factory(args, **_options):
        calls.append(args)
        return FakeProcess(args)

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(_runtime_tree(tmp_path))},
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
        device_service=StaticDeviceService(),
    )
    try:
        manager.start(model, "test/model", backend="cpu")
        assert "--mmproj" not in calls[0]
        vision = manager.start(model, "test/model", backend="cpu", projector_path=projector)
        assert calls[1][calls[1].index("--mmproj") + 1] == str(projector.resolve())
        assert manager.start(model, "test/model", backend="cpu", projector_path=projector) is vision
        assert len(calls) == 2
    finally:
        manager.stop()


def test_explicit_multiple_gpus_pass_exact_device_list(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    device_service = StaticDeviceService(device_count=2)
    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
        device_service=device_service,
    )

    connection = manager.start(
        model,
        "test/model",
        backend="gpu",
        device_ids=("gpu-0", "gpu-1"),
    )

    assert connection.backend == "vulkan"
    assert connection.device_ids == ("gpu-0", "gpu-1")
    assert calls[0].args[calls[0].args.index("--device") + 1] == "Vulkan0,Vulkan1"
    assert device_service.resolve_requests == [("gpu-0", "gpu-1")]
    manager.stop()


def test_operator_forced_vulkan_ignores_saved_devices_and_reuses_runtime(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    manager = LlamaServerManager(
        environment={
            "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
            "GEIST_LLAMA_ACCELERATION": "vulkan",
        },
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=lambda: 43123,
        device_service=StaticDeviceService(),
    )

    first = manager.start(
        model,
        "test/model",
        backend="cpu",
        device_ids=("gpu-stale",),
    )
    second = manager.start(
        model,
        "test/model",
        backend="gpu",
        device_ids=("gpu-other",),
    )

    assert first is second
    assert first.backend == "vulkan"
    assert first.device_ids == ()
    assert len(calls) == 1
    assert "--device" not in calls[0].args
    manager.stop()


def test_explicit_gpu_does_not_fall_back_to_cpu(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    def fail_health(*_args):
        raise RuntimeError("driver rejected startup")

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=process_factory,
        health_probe=fail_health,
        port_factory=lambda: 43123,
        device_service=StaticDeviceService(),
    )

    try:
        manager.start(model, "test/model", backend="gpu", device_ids=("gpu-0",))
    except RuntimeError as error:
        assert "driver rejected startup" in str(error)
    else:
        raise AssertionError("explicit GPU startup should fail")

    assert len(calls) == 1
    assert "vulkan" in calls[0].args[0]


def test_unavailable_saved_gpu_fails_and_sets_error_status(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")

    def process_factory(*_args, **_options):
        raise AssertionError("unavailable selection must fail before process startup")

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        device_service=StaticDeviceService(),
    )

    with pytest.raises(ValueError, match="unavailable"):
        manager.start(model, "test/model", backend="gpu", device_ids=("gpu-missing",))

    status = manager.public_status()
    assert status["status"] == "error"
    assert "unavailable" in status["detail"]


def test_stop_during_device_discovery_preserves_stopped_status(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    entered_inventory = threading.Event()
    release_inventory = threading.Event()
    result = []

    class BlockingFailedDeviceService:
        def inventory(self):
            entered_inventory.set()
            assert release_inventory.wait(timeout=2)
            raise RuntimeError("inventory failed")

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=lambda *_args, **_options: None,
        health_probe=lambda *_args: None,
        device_service=BlockingFailedDeviceService(),
    )

    def start_and_capture_error():
        try:
            manager.start(model, "test/model")
        except RuntimeError as error:
            result.append(error)

    starter = threading.Thread(target=start_and_capture_error)
    starter.start()
    assert entered_inventory.wait(timeout=2)

    manager.stop()
    release_inventory.set()
    starter.join(timeout=2)

    assert not starter.is_alive()
    assert result and "cancelled" in str(result[0])
    assert manager.public_status()["status"] == "stopped"


def test_same_model_and_artifact_restart_when_device_selection_changes(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    manager = LlamaServerManager(
        environment={"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)},
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=iter((43123, 43124)).__next__,
        device_service=StaticDeviceService(device_count=2),
    )

    manager.start(model, "test/model", backend="gpu", device_ids=("gpu-0",))
    manager.start(model, "test/model", backend="gpu", device_ids=("gpu-1",))

    assert len(calls) == 2
    assert calls[0].terminated is True
    assert calls[1].args[calls[1].args.index("--device") + 1] == "Vulkan1"
    manager.stop()


def test_same_model_id_with_different_artifact_restarts_server(tmp_path):
    runtime = _runtime_tree(tmp_path)
    first_model = tmp_path / "first.gguf"
    second_model = tmp_path / "second.gguf"
    first_model.write_bytes(b"GGUFfirst")
    second_model.write_bytes(b"GGUFsecond")
    calls = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        calls.append(process)
        return process

    manager = LlamaServerManager(
        environment={
            "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
            "GEIST_LLAMA_ACCELERATION": "cpu",
        },
        process_factory=process_factory,
        health_probe=lambda *_args: None,
        port_factory=iter((43123, 43124)).__next__,
    )

    first = manager.start(first_model, "custom/model")
    second = manager.start(second_model, "custom/model")

    assert first.model_path == str(first_model.resolve())
    assert second.model_path == str(second_model.resolve())
    assert len(calls) == 2
    assert calls[0].terminated is True
    manager.stop()


def test_stop_can_terminate_process_while_health_probe_is_waiting(tmp_path):
    runtime = _runtime_tree(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")
    entered_health = threading.Event()
    process_holder = []
    result = []

    def process_factory(args, **_options):
        process = FakeProcess(args)
        process_holder.append(process)
        return process

    def health_probe(_base_url, _api_key, process, _timeout):
        entered_health.set()
        while process.poll() is None:
            time.sleep(0.01)
        raise RuntimeError("process stopped")

    manager = LlamaServerManager(
        environment={
            "GEIST_LLAMA_RUNTIME_ROOT": str(runtime),
            "GEIST_LLAMA_ACCELERATION": "cpu",
        },
        process_factory=process_factory,
        health_probe=health_probe,
        port_factory=lambda: 43123,
    )

    def start_and_capture_error():
        try:
            manager.start(model, "test/model")
        except RuntimeError as error:
            result.append(error)

    starter = threading.Thread(target=start_and_capture_error)
    starter.start()
    assert entered_health.wait(timeout=2)

    manager.stop()
    starter.join(timeout=2)

    assert not starter.is_alive()
    assert result and "cancelled" in str(result[0])
    assert process_holder[0].terminated is True
    assert manager.public_status()["status"] == "stopped"


@pytest.mark.parametrize("compatible", ["cpu", "vulkan"])
def test_qwen4_auto_skips_stale_server_at_discovery_and_startup(tmp_path, monkeypatch, compatible):
    from agents.model_ids import QWEN4_GGUF_ID

    runtime = _runtime_tree(tmp_path)
    env = {"GEIST_LLAMA_RUNTIME_ROOT": str(runtime)}
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFtest")

    def version(args, **kwargs):
        build = 13368 if Path(args[0]).parent.name == compatible else 10068
        return subprocess.CompletedProcess(
            args, 0, stdout=f"version: test (build {build})".encode()
        )

    monkeypatch.setattr(subprocess, "run", version)
    assert llama_server_runtime_available(env, minimum_build=13368)
    stale = "cpu" if compatible == "vulkan" else "vulkan"
    forced = {**env, "GEIST_LLAMA_ACCELERATION": stale}
    assert not llama_server_runtime_available(forced, minimum_build=13368)
    manager = LlamaServerManager(
        environment=env,
        process_factory=lambda args, **kwargs: FakeProcess(args),
        health_probe=lambda *args: None,
        device_service=StaticDeviceService(),
    )
    try:
        assert manager.start(model, QWEN4_GGUF_ID).backend == compatible
        with pytest.raises(RuntimeError, match="requires llama-server"):
            manager.start(
                model,
                QWEN4_GGUF_ID,
                backend="cpu" if stale == "cpu" else "gpu",
                device_ids=[] if stale == "cpu" else ["gpu-0"],
            )
    finally:
        manager.stop()


def test_qwen4_version_probe_retries_timeout_and_caches_success(tmp_path, monkeypatch):
    runtime = _runtime_tree(tmp_path)
    env = {"GEIST_LLAMA_RUNTIME_ROOT": str(runtime), "GEIST_LLAMA_ACCELERATION": "cpu"}
    calls = []

    def version(args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(args, 3)
        return subprocess.CompletedProcess(args, 0, stdout=b"version: test (build 13368)")

    monkeypatch.setattr(subprocess, "run", version)
    assert not llama_server_runtime_available(env, minimum_build=13368)
    assert llama_server_runtime_available(env, minimum_build=13368)
    assert llama_server_runtime_available(env, minimum_build=13368)
    assert len(calls) == 2

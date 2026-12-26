"""Lossless in-memory episode buffering and transactional success publication."""

import json
import os
import re
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import time

ROOT = Path(__file__).resolve().parents[1] / "datasets"
TASKS = ("cloth_folding", "rigid_pick_place")
CAMS = ("head", "left_wrist", "right_wrist")


@contextmanager
def catalog_lock():
    import msvcrt

    ROOT.mkdir(exist_ok=True)
    with (ROOT / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def entries():
    index = ROOT / "index.json"
    return json.loads(index.read_text(encoding="utf8")) if index.exists() else []


def index_write(rows):
    temp = ROOT / "index.tmp"
    temp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(ROOT / "index.json")


def episode_path(key):
    if not re.fullmatch(r"(cloth_folding|rigid_pick_place)-episode_[0-9]{4,}", key):
        raise ValueError("Invalid episode ID")
    task, name = key.split("-")
    return ROOT / task / name


def delete(key):
    prefix = episode_path(key)
    with catalog_lock():
        rows = entries()
        if not any(e["id"] == key for e in rows):
            raise FileNotFoundError(key)
        moved = []
        try:
            for suffix in (".hdf5", "_meta.json", "_thumb.jpg"):
                path = Path(str(prefix) + suffix)
                pending = path.with_suffix(path.suffix + ".deleting")
                path.rename(pending)
                moved.append((path, pending))
            index_write([e for e in rows if e["id"] != key])
        except OSError:
            for path, pending in reversed(moved):
                pending.rename(path)
            raise
        for _, pending in moved:
            pending.unlink()


def pack(images, compress):
    import numpy as np

    data = {}
    for cam in CAMS:
        depth = images[cam + "_depth"]
        mm = np.where(np.isfinite(depth) & (depth > 0) & (depth < 65.535), depth, 0)
        data[cam + "_depth"] = compress(np.rint(mm * 1000).astype(np.uint16).tobytes())
        data[cam + "_rgb"] = compress(images[cam + "_rgb"].tobytes())
    return data


class DatasetRecorder:
    def __init__(self):
        # Kit ships a fast lossless block codec. Use DEFLATE on installations
        # without that optional bundle; files on disk always use HDF5 gzip.
        from functools import partial

        base = Path(os.environ.get("ISAAC_SIM_DIR", r"D:\IsaacSim\6.2.0"))
        sys.path.append(str(base / "exts/isaacsim.robot_setup.sysid/pip_prebundle"))
        try:
            from lz4 import block

            self.compress, self.unpack = block.compress, block.decompress
        except ImportError:
            self.compress, self.unpack = partial(zlib.compress, level=1), None
        self.pool = ThreadPoolExecutor(3, thread_name_prefix="capture")
        self.writer = ThreadPoolExecutor(1, thread_name_prefix="hdf5")
        self.enabled = True
        self.last_id = self.error = self.saving = None
        self.reset()

    def reset(self):
        for _, future in getattr(self, "frames", []):
            future.cancel()
        self.frames = []
        self.source = None
        self.error = None
        self.done = False

    def begin(self, source):
        if self.enabled and not self.done and not self.source:
            self.source = source

    def sample(self, rows, images, metrics, config):
        if not self.source or self.done:
            return
        import psutil

        # Long demonstrations may continue while there is room for the compressed episode.
        low_memory = len(self.frames) % 20 == 0 and psutil.virtual_memory().available < 512 * 1024**2
        if not images or (len(self.frames) > 24 and not self.frames[-24][1].done()) or low_memory:
            self.reset()
            self.done = True
            self.error = "Incomplete capture discarded (missing frame or buffer capacity)"
            return
        selected = {c + "_" + m: images[c + "_" + m] for c in CAMS for m in ("rgb", "depth")}
        self.frames.append((rows, self.pool.submit(pack, selected, self.compress)))
        if metrics["task_success"]:
            frames, self.frames = self.frames, []
            self.done = True
            meta = {
                "task": config["task_preset"],
                "visual_preset": config["visual_preset"],
                "cloth_asset": config.get("cloth_asset") if config["task_preset"] == "cloth_folding" else None,
                "fabric": config.get("fabric"),
                "source": self.source,
                "final_metrics": metrics,
                "created_s": time(),
                "frames": len(frames),
            }
            self.saving = self.writer.submit(self.save, frames, meta)

    def save(self, frames, meta):
        import uuid

        import numpy as np
        from PIL import Image

        folder = ROOT / meta["task"]
        folder.mkdir(parents=True, exist_ok=True)
        stem = str(folder / ("." + uuid.uuid4().hex))
        try:
            try:
                import h5py
            except ModuleNotFoundError:
                base = Path(os.environ.get("ISAAC_SIM_DIR", r"D:\IsaacSim\6.2.0"))
                sys.path.append(str(base / "exts/isaacsim.replicator.episode_recorder/pip_prebundle"))
                import h5py
            count = len(frames)
            with h5py.File(stem + ".hdf5", "w") as h5:
                for key in frames[0][0]:
                    h5.create_dataset(
                        key,
                        data=np.asarray([row[key] for row, _ in frames]),
                        compression="gzip",
                        compression_opts=1,
                    )
                h5["task_metrics"].attrs["columns"] = "area_ratio,on_table,task_progress,task_success"
                h5["observations/tcp_pose"].attrs["units"] = "metres,radians (XYZ Euler)"
                thumbs = []
                for i, (_, future) in enumerate(frames):
                    for key, packed in future.result().items():
                        rgb = key.endswith("_rgb")
                        shape = (480, 640, 3) if rgb else (480, 640)
                        dtype = np.uint8 if rgb else np.uint16
                        path = "observations/images/" + key
                        if i == 0:
                            h5.create_dataset(
                                path,
                                (count, *shape),
                                dtype=dtype,
                                chunks=(1, *shape),
                                compression="gzip",
                                compression_opts=1,
                            )
                        raw = self.unpack(packed) if self.unpack else None
                        chunk = zlib.compress(raw, 1) if raw is not None else packed
                        h5[path].id.write_direct_chunk((i,) + (0,) * len(shape), chunk)
                        if key == "head_rgb" and i in (0, count - 1):
                            arr = np.frombuffer(
                                raw if raw is not None else zlib.decompress(packed), dtype
                            ).reshape(shape)
                            thumbs.append(Image.fromarray(arr).resize((240, 180)))
            meta["duration_s"] = frames[-1][0]["timestamps_s"] - frames[0][0]["timestamps_s"]
            thumb = Image.new("RGB", (480, 180))
            for i, img in enumerate(thumbs):
                thumb.paste(img, (i * 240, 0))
            thumb.save(stem + "_thumb.jpg")
            with catalog_lock():
                rows = entries()
                serial = max([int(p.stem.split("_")[-1]) for p in folder.glob("episode_*.hdf5")] + [0]) + 1
                name = f"episode_{serial:04d}"
                meta["id"] = meta["task"] + "-" + name
                meta["hdf5"] = str(folder / (name + ".hdf5"))
                Path(stem + "_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
                published = []
                try:
                    for suffix in (".hdf5", "_thumb.jpg", "_meta.json"):
                        path = folder / (name + suffix)
                        Path(stem + suffix).rename(path)
                        published.append(path)
                    index_write([meta, *rows])
                except OSError:
                    for path in published:
                        path.unlink(missing_ok=True)
                    raise
                self.last_id = meta["id"]
        except Exception as exc:  # noqa: BLE001 - surface worker errors in telemetry
            self.error = str(exc)
            import traceback

            traceback.print_exc()
        finally:
            for suffix in (".hdf5", "_thumb.jpg", "_meta.json"):
                Path(stem + suffix).unlink(missing_ok=True)

    def close(self):
        self.reset()
        self.pool.shutdown()
        self.writer.shutdown()

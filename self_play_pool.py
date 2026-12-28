import torch
import multiprocessing as mp
import os
import time
import traceback
from alpha_mcts import AMCTS
from model import ResNet
import random
import numpy as np
from self_play import self_play
import queue

def _worker_main(worker_id: int, device_str: str,
                game_cls, model_cfg: dict
                , args: dict, task_q, result_queue):
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        device = torch.device(device_str)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        
        game = game_cls()
        init_state = game.get_initial_state()
        enc_shape = game.get_encoded_state(init_state).shape
        action_size = game.action_size

        local_model = ResNet(game, **model_cfg).to(device)
        local_model.eval()
        mcts = AMCTS(game, args, local_model)
        
        result_queue.put(("ready", worker_id, device_str))
        
        while True:
            msg = task_q.get()
            if msg[0] == "stop":
                break
            if msg[0] != "run":
                raise RuntimeError(f"Unexpected task message: {msg!r}")
            _, iteration, weights_np, num_games_i, seed_i = msg
            local_model.load_state_dict({k: torch.from_numpy(v) for k, v in weights_np.items()}, strict=True)
            assert not local_model.training
            random.seed(seed_i)
            np.random.seed(seed_i)
            torch.manual_seed(seed_i)
            if device.type == "cuda":
                torch.cuda.manual_seed(seed_i)

            with torch.inference_mode():
                examples, outcomes, plies = self_play(game, mcts, args, num_games_i)
            if len(examples) == 0:
                states = np.empty((0,*enc_shape), dtype=np.float32)
                pis = np.empty((0,action_size), dtype=np.float32)
                zs = np.empty((0,), dtype=np.float32)
            else:
                states = np.ascontiguousarray(np.stack([e[0] for e in examples]), dtype=np.float32)
                pis = np.ascontiguousarray(np.stack([e[1] for e in examples]), dtype=np.float32)
                zs = np.ascontiguousarray([e[2] for e in examples], dtype=np.float32)

            result_queue.put(("ok", worker_id, states, pis, zs, outcomes, plies))

        

    except Exception:
        try:
            result_queue.put(('err', worker_id, traceback.format_exc()))
        except Exception:
            pass
class SelfPlayPool:
    def __init__(self, use_cuda: bool, game_cls, model_cfg: dict, args: dict, num_workers: int = 4, startup_timeout: float = 60.0):
        if num_workers < 1: raise ValueError(f"Number of workers: {num_workers}")

        self.num_gpus = torch.cuda.device_count() if use_cuda else 0
        self.num_workers = num_workers
        self._closed = False
        self.workers = []
        self.worker_devices = {}
        ctx = mp.get_context("spawn")
        self.task_queues = [ctx.Queue() for _ in range(num_workers)]
        self.result_queue = ctx.Queue()

        for wid in range(num_workers):
            device_str = f"cuda:{wid % self.num_gpus}" if self.num_gpus > 0 else "cpu"
            p = ctx.Process(
                target=_worker_main,
                args=(
                    wid,
                    device_str,
                    game_cls,
                    model_cfg,
                    args,
                    self.task_queues[wid],
                    self.result_queue
                ),
                daemon=False
            )
            self.workers.append(p)
        
        env_keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        saved_env = {k: os.environ.get(k) for k in env_keys}
        try:
            try:
                for k in env_keys:
                    os.environ[k] = "1"
                for p in self.workers:
                    p.start()
            finally:
                for k, old_val in saved_env.items():
                    if old_val is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = old_val

            deadline = time.monotonic() + startup_timeout
            while len(self.worker_devices) < num_workers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Only {len(self.worker_devices)}/{num_workers} workers became ready within {startup_timeout:.0f}s")
                try:
                    msg = self.result_queue.get(timeout=min(remaining, 0.5))
                except queue.Empty:
                    self._raise_if_workers_dead(f"startup")
                    continue
                            
                if msg[0] == "ready":
                    _, wid, device_str = msg
                    if wid in self.worker_devices:
                        raise RuntimeError(f"Duplicate ready message from worker {wid}")
                    self.worker_devices[wid] = device_str
                elif msg[0] == "err":
                    _, wid, tb = msg
                    raise RuntimeError(f"Worker {wid} failed during startup:\n{tb}")
                else:
                    raise RuntimeError(f"Unexpected startup message: {msg!r}")  # !r gives type and whitespace details
        except Exception:
            self.close(force=True)
            raise

    def _raise_if_workers_dead(self, phase: str):
        dead = [
            (wid, p.exitcode)
            for wid, p in enumerate(self.workers)
            if p.exitcode is not None
        ]
        if not dead:
            return
        try:
            while True:
                late_msg = self.result_queue.get(timeout=0.2)
                if late_msg[0] == "err":
                    _, wid, tb = late_msg
                    raise RuntimeError(
                        f"Worker {wid} failed during {phase}: \n{tb}"
                    )
        except queue.Empty:
            pass
        raise RuntimeError(
            f"Worker(s) exited unexpectedly during {phase}: {dead}"
        )
        
    
    
    def collect(self, iteration, model, total_games, base_seed):
    
        base, rem = divmod(total_games, self.num_workers)
        counts = [base + (1 if i < rem else 0) for i in range(self.num_workers)]
        expected = sum(1 for n in counts if n > 0)
        if expected == 0:
            return [], {1:0, 0:0, -1:0}, 0
        #creating statistically independent seeds for each worker that are repeatable
        ss = np.random.SeedSequence([base_seed, iteration])
        child_seeds = [
            int(c.generate_state(1, dtype=np.uint32)[0])
            for c in ss.spawn(self.num_workers)
        ]

        weights_np = {
            k: v.detach().cpu().numpy()
            for k, v in model.state_dict().items()
        }

        

        by_worker = {}

        try:
            for wid, n_i in enumerate(counts):
                if n_i > 0:
                    self.task_queues[wid].put(("run", iteration, weights_np, n_i, child_seeds[wid]))
            while len(by_worker) < expected:
                try:
                    msg = self.result_queue.get(timeout=0.2)
                except queue.Empty:
                    self._raise_if_workers_dead(f"iteration {iteration}")
                    continue
                if msg[0] == "err":
                    _, wid, tb = msg
                    raise RuntimeError(f"Worker {wid} crashed:\n{tb}")
                _, wid, states, pis, zs, outcomes, plies = msg
                by_worker[wid] = (states, pis, zs, outcomes, plies)

        except Exception:
            self.close(force=True)
            raise
        #deterministic merge
        memory = []
        total_outcomes = {1: 0, 0: 0, -1: 0}
        total_plies = 0
        for wid in sorted(by_worker):
            states, pis, zs, outcomes, plies = by_worker[wid]
            memory.extend(zip(states,pis,zs.tolist()))
            total_plies+=plies
            for k,v in outcomes.items():
                total_outcomes[k] = total_outcomes.get(k, 0) + v

        return memory, total_outcomes, total_plies

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close(force=(exc_type is not None))
        return False # Never swallow exceptions from the training loop


    def close(self, force: bool = False):
        if getattr(self, "_closed", False):
            return
        self._closed = True

        workers = getattr(self, "workers", [])
        task_queues = getattr(self, "task_queues", [])
        result_queue = getattr(self, "result_queue", None)
        
        def _drain_results():
            if result_queue is None:
                return
            while True:
                try:
                    result_queue.get_nowait()
                except (queue.Empty, EOFError, ValueError, OSError):
                    break

        try:
            # 1. Police phase, safe to interrupt with Ctrl + C
            if not force:
                for q, p in zip(task_queues, workers):
                    if p.is_alive():
                        try:
                            q.put(("stop",), timeout=1.0)
                        except Exception:
                            pass
                _drain_results()
                for p in workers:
                    if p.is_alive():
                        p.join(timeout=5.0)
                    _drain_results()
        finally:
            #guaranteed phase: always runs, even if polite phase threw or got Ctrl+C
            _drain_results()
            for p in workers:
                try:
                    if p.is_alive():
                        p.terminate()
                except Exception:
                    pass

            for p in workers:
                try:
                    if p.pid is not None:
                        p.join(timeout=2.0) # the wait for last terminate
                    if p.is_alive():
                        p.kill()    #SIGKILL
                        p.join(timeout=1.0)
                except Exception:
                    pass
            for q in [*task_queues, result_queue]:
                if q is None:
                    continue
                try:
                    q.cancel_join_thread()  #Don't hang waiting to flush unread bytes
                    q.close()
                except Exception:
                    pass
        

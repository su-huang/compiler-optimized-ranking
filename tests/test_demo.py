"""Lightweight serving tests: explicit doubles, never a production mock mode."""

import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import httpx
from src.serving.batching import AdaptiveBatcher, QueueFullError
from src.serving import app as serving
from src.serving.canary import CanaryRouter


class BatchingTests(unittest.IsolatedAsyncioTestCase):
    async def test_order_and_metadata(self):
        b = AdaptiveBatcher(lambda xs: [x * 2 for x in xs])
        b.start()
        results = await asyncio.gather(
            *(b.submit(i, with_metadata=True) for i in range(8))
        )
        self.assertEqual([r[0] for r in results], list(range(0, 16, 2)))
        for _, metadata in results:
            self.assertGreaterEqual(metadata["batch_size"], 1)
            self.assertGreaterEqual(metadata["queue_ms"], 0)
        await b.stop()

    async def test_error_and_wrong_length(self):
        for fn in [lambda xs: [], lambda xs: 1 / 0]:
            b = AdaptiveBatcher(fn)
            b.start()
            results = await asyncio.gather(
                b.submit(1), b.submit(2), return_exceptions=True
            )
            self.assertTrue(all(isinstance(r, Exception) for r in results))
            await b.stop()

    async def test_timeout_cancellation_and_reuse(self):
        b = AdaptiveBatcher(lambda xs: (time.sleep(0.06) or xs), max_window_ms=1)
        b.start()
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(b.submit(1), 0.01)
        self.assertEqual(await b.submit(2), 2)
        task = asyncio.create_task(b.submit(3))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await b.stop()
        self.assertTrue(b._worker_task.done())

    async def test_shutdown_settles_inflight_and_queued(self):
        b = AdaptiveBatcher(lambda xs: (time.sleep(0.08) or xs), max_batch_size=1)
        b.start()
        tasks = [asyncio.create_task(b.submit(i)) for i in range(3)]
        await asyncio.sleep(0.02)
        await b.stop()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        self.assertTrue(all(isinstance(r, RuntimeError) for r in results))
        self.assertTrue(b._worker_task.done())
        self.assertEqual(b.queue_depth, 0)

    async def test_queue_bound(self):
        b = AdaptiveBatcher(lambda xs: xs, max_queue_size=1)
        b.start()
        one = asyncio.create_task(b.submit(1))
        await asyncio.sleep(0)
        with self.assertRaises(QueueFullError):
            await b.submit(2)
        await one
        await b.stop()


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.batchers = []

        def fake(xs):
            return [
                dict(
                    preferred="text_b",
                    confidence=0.8,
                    timing={"model_ms": 1.0, "tokenization_ms": 0.2},
                )
                for _ in xs
            ]

        for name in ["stable", "canary"]:
            b = AdaptiveBatcher(fake)
            b.start()
            self.batchers.append(b)
            serving.model_state[name + "_batcher"] = b
        serving.model_state.update(
            ready=True, canary_router=CanaryRouter(canary_traffic_fraction=0)
        )
        serving._tokens = 30
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=serving.app), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        await asyncio.gather(*(b.stop() for b in self.batchers))
        serving.model_state.clear()

    async def test_prediction(self):
        r = await self.client.post(
            "/predict", json={"text_a": "Good", "text_b": "Great"}
        )
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["preferred"], "text_b")
        self.assertEqual(d["served_by"], "stable")
        self.assertEqual(d["timing"]["batch_size"], 1)
        self.assertGreater(d["timing"]["server_ms"], d["timing"]["queue_ms"])

    async def test_invalid(self):
        for value in ["", "  ", "x" * 2001, 12, None]:
            r = await self.client.post(
                "/predict", json={"text_a": value, "text_b": "ok"}
            )
            self.assertEqual(r.status_code, 422)
        self.assertEqual(
            (await self.client.post("/predict", content=b"x" * 33000)).status_code, 413
        )

    async def test_unavailable_and_admin(self):
        self.assertEqual((await self.client.post("/canary/reset")).status_code, 404)
        self.assertEqual((await self.client.get("/metrics")).status_code, 404)
        serving.model_state["ready"] = False
        self.assertEqual(
            (
                await self.client.post("/predict", json={"text_a": "a", "text_b": "b"})
            ).status_code,
            503,
        )
        self.assertEqual((await self.client.get("/")).status_code, 200)

    async def test_timeout_and_limit(self):
        with patch.object(serving, "REQUEST_TIMEOUT", 0.001):
            r = await self.client.post("/predict", json={"text_a": "a", "text_b": "b"})
            self.assertEqual(r.status_code, 504)
        serving._tokens = 0
        self.assertEqual(
            (
                await self.client.post("/predict", json={"text_a": "a", "text_b": "b"})
            ).status_code,
            429,
        )

    async def test_disconnect_cancels_waiter(self):
        class Disconnected:
            async def is_disconnected(self):
                return True

        with self.assertRaises(serving.HTTPException) as error:
            await serving.predict(
                serving.PredictRequest(text_a="a", text_b="b"), Disconnected()
            )
        self.assertEqual(error.exception.status_code, 499)
        self.assertEqual(len(self.batchers[0]._pending), 0)

    async def test_fallback(self):
        serving.model_state["canary_router"].canary_traffic_fraction = 1
        self.batchers[1].predict_fn = lambda xs: 1 / 0
        r = await self.client.post("/predict", json={"text_a": "a", "text_b": "b"})
        self.assertEqual(r.json()["served_by"], "stable")
        self.assertIn("fallback", r.json()["route"])


class CanaryIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_broken_canary_leaves_stable_serving(self):
        def fake(xs):
            return [
                dict(preferred="text_a", confidence=0.9, timing={"model_ms": 1.0})
                for _ in xs
            ]

        async def start_variant(variant, directory, device):
            if variant == "canary":
                raise RuntimeError("corrupt canary checkpoint")
            batcher = AdaptiveBatcher(fake)
            batcher.start()
            return batcher

        no_accel = SimpleNamespace(is_available=lambda: False)
        torch = SimpleNamespace(
            device=lambda name: name, cuda=no_accel, backends=SimpleNamespace(mps=no_accel)
        )
        with patch.dict("sys.modules", {"torch": torch}), patch.object(
            serving, "_start_variant", start_variant
        ), patch.dict("os.environ", {"CANARY_TRAFFIC_FRACTION": "1"}):
            async with serving.lifespan(serving.app):
                serving._tokens = 30
                router = serving.model_state["canary_router"]
                self.assertTrue(serving.model_state["ready"])
                self.assertFalse(router.available)
                router.reset()  # must not resurrect routing to a missing model
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=serving.app), base_url="http://test"
                ) as client:
                    r = await client.post("/predict", json={"text_a": "a", "text_b": "b"})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["served_by"], "stable")
                self.assertEqual(r.json()["route"], "stable")

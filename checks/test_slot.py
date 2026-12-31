"""Exercise the cache plan without a model, service or GPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np

from kotowari.slot import Prompt, Slot, boundaries


def prompt(length, variant=(0, 0.0)):
    return Prompt(np.arange(length, dtype="<i4"), [], variant)


class SlotTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.slot = Slot(chunk=4096)
        self.slot.rpc = AsyncMock(return_value=[])

    async def test_common_prefix_rewinds_to_a_cold_boundary(self):
        await self.slot.prefill(prompt(5296), {})
        followup = prompt(5296)
        followup.ids[4999] = 1
        result = await self.slot.prefill(followup, {})
        self.assertEqual(result["cache_n"], 4096)
        self.slot.rpc.assert_any_await("restore", 4096)
        self.assertEqual(result["prompt_n"], 1200)

    async def test_variant_scale_and_cache_disable_are_isolated(self):
        for variant in [(0, 0.0), (1, 1.0), (1, 0.5), (0, 0.0)]:
            request = prompt(5296, variant)
            self.assertEqual((await self.slot.prefill(request, {}))["cache_n"], 0)
            self.assertEqual((await self.slot.prefill(request, {}))["cache_n"], 5296)
        cold = await self.slot.prefill(request, {"cache_prompt": False})
        self.assertEqual(cold["cache_n"], 0)
        self.assertEqual(self.slot.checkpoints, [])

    def test_image_identity_limits_reuse(self):
        a, b = prompt(400), prompt(400)
        a.images.append(SimpleNamespace(start=127, digest=b"a", h=12, w=36))
        self.assertEqual(a.common(b), 127)
        b.images.append(SimpleNamespace(start=127, digest=b"b", h=12, w=36))
        self.assertEqual(a.common(b), 127)
        b.images[0].digest = b"a"
        self.assertEqual(a.common(b), 400)
        b.images[0].h, b.images[0].w = 36, 12
        self.assertEqual(a.common(b), 127)

    def test_plans_cover_the_prompt_exactly(self):
        for n in (1, 128, 129, 4103, 8000, 8192, 1048576):
            for chunk in (4096, 6144, 8192):
                ends = list(boundaries(n, chunk))
                self.assertEqual(ends[-1], n)
                self.assertTrue(all(0 < d <= chunk for d in np.diff([0] + ends)))

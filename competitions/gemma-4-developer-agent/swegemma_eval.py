"""Run `swegemma eval` with the context settings that scoring adds on top of the CLI.

Scoring (scripts/inference.py, HARNESS_README section 7.2) compacts old events and caches
the prompt prefix, so that long sessions stay inside the 32,768-token window. The CLI leaves
both unset, which makes long sessions fail with ContextWindowExceededError instead.

Sync tools also run in a worker thread here. ADK calls them on the event loop, so with
--concurrency above 1 a command that hangs until its timeout froze every task in flight:
rich_4006's repro (an infinite loop) stalled the three tasks beside it for 240 s in each run
from exp006 to exp009. swegemma guards each task's tools with its own threading.RLock.
Takes the same arguments as `swegemma eval`.
"""

import asyncio
import functools
import inspect
import sys

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.tools.function_tool import FunctionTool
from swegemma import cli
from swegemma.config import EvalConfig


def scoring_config(*args, **kwargs) -> EvalConfig:
    kwargs.setdefault(
        "events_compaction_config",
        EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14_336, event_retention_size=5
        ),
    )
    kwargs.setdefault(
        "context_cache_config",
        ContextCacheConfig(min_tokens=2_048, ttl_seconds=1_800, cache_intervals=10),
    )
    return EvalConfig(*args, **kwargs)


_invoke_on_loop = FunctionTool._invoke_callable


async def _invoke_in_thread(self, target, args_to_call):
    """Run sync tools in a worker thread; async ones are awaited as before."""
    if inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(
        getattr(target, "__call__", None)
    ):
        return await _invoke_on_loop(self, target, args_to_call)
    return await asyncio.to_thread(functools.partial(target, **args_to_call))


if __name__ == "__main__":
    cli.EvalConfig = scoring_config
    FunctionTool._invoke_callable = _invoke_in_thread
    sys.exit(cli.main(["eval", *sys.argv[1:]]))

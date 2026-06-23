"""LibTV video generation adapter.

This provider lets OpenMontage hand video-shot generation to the LibTV canvas
CLI while keeping the normal provider discovery and selector flow.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)


class LibTVVideo(BaseTool):
    name = "libtv_video"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "libtv"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = ["cmd:libtv"]
    install_instructions = (
        "Install and log in to LibTV CLI, then bind a canvas with "
        "`libtv project use <projectUuid>` or pass project_uuid."
    )
    agent_skills = ["libtv-cli", "ai-video-gen"]

    capabilities = ["text_to_video", "image_to_video", "reference_to_video"]
    supports = {
        "text_to_video": True,
        "image_to_video": True,
        "reference_to_video": True,
        "multiple_reference_images": True,
        "reference_video": True,
        "reference_audio": True,
        "aspect_ratio": True,
        "canvas_nodes": True,
        "video_clip_timeline": True,
    }
    best_for = [
        "projects that should spend video-generation credits through a LibTV membership",
        "canvas-based shot iteration with reusable image, video, and audio nodes",
        "text-to-video, image-to-video, and mixed-reference video generation",
    ]
    not_good_for = ["offline generation", "headless deployment without a bound LibTV project"]
    fallback_tools = ["seedance_video", "runway_video", "kling_video", "veo_video", "minimax_video"]
    quality_score = 0.92

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "operation": {
                "type": "string",
                "enum": ["text_to_video", "image_to_video", "reference_to_video"],
                "default": "text_to_video",
            },
            "project_uuid": {
                "type": "string",
                "description": "Optional LibTV canvas UUID. If omitted, LibTV reads .libtv/project.json.",
            },
            "group": {"type": "string", "description": "Optional LibTV group name or id."},
            "node_name": {
                "type": "string",
                "description": "LibTV video node display name. Defaults to a timestamped OpenMontage shot name.",
            },
            "model": {
                "type": "string",
                "default": "Seedance 2.0 VIP",
                "description": "LibTV video model display name, for example 'Seedance 2.0 VIP'.",
            },
            "mode_type": {
                "type": "string",
                "enum": [
                    "text2video",
                    "singleImage2video",
                    "frames2video",
                    "image2video",
                    "video2video",
                    "videoEdit2video",
                    "audio2video",
                    "mixed2video",
                ],
                "description": "LibTV modeType. Defaults from operation and references.",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": ["adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                "default": "16:9",
            },
            "resolution": {"type": "string", "default": "720p"},
            "duration": {"type": "string", "default": "5"},
            "count": {"type": "integer", "default": 1},
            "enable_sound": {"type": "boolean", "default": True},
            "search_enabled": {"type": "boolean", "default": True},
            "reference_image_path": {"type": "string"},
            "reference_image_paths": {"type": "array", "items": {"type": "string"}},
            "reference_video_paths": {"type": "array", "items": {"type": "string"}},
            "reference_audio_paths": {"type": "array", "items": {"type": "string"}},
            "reference_node_names": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Existing LibTV upstream node names or ids to connect on the left.",
            },
            "reuse_existing_node": {
                "type": "boolean",
                "default": True,
                "description": "Update and run an existing node with the same name instead of failing create.",
            },
            "download_result": {
                "type": "boolean",
                "default": True,
                "description": "Download the first output URL to output_path when LibTV returns one.",
            },
            "output_path": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=500, network_required=True
    )
    retry_policy = RetryPolicy(max_retries=1, retryable_errors=["timeout"])
    idempotency_key_fields = ["prompt", "model", "mode_type", "duration", "node_name"]
    side_effects = [
        "creates or updates LibTV canvas nodes",
        "uploads local reference media to LibTV",
        "may spend LibTV membership credits when --run is triggered",
        "optionally downloads result video to output_path",
    ]
    user_visible_verification = [
        "Open the LibTV canvas and inspect the generated node result",
        "Watch downloaded output for motion coherence, pacing, and prompt fit",
    ]

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if shutil.which("libtv") else ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        # LibTV membership credit usage is account/model specific and not exposed
        # through OpenMontage. Keep the OpenMontage cash estimate at zero.
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 180.0

    def dry_run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        plan = self._build_plan(inputs, dry_run=True)
        return {
            "tool": self.name,
            "status": self.get_status().value,
            "estimated_cost_usd": self.estimate_cost(inputs),
            "estimated_runtime_seconds": self.estimate_runtime(inputs),
            "would_execute": self.get_status() == ToolStatus.AVAILABLE,
            "libtv_plan": plan,
        }

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        if self.get_status() != ToolStatus.AVAILABLE:
            return ToolResult(success=False, error=self.install_instructions)

        start = time.time()
        plan = self._build_plan(inputs, dry_run=False)
        try:
            uploaded_nodes = self._upload_reference_media(inputs, plan)
            left_nodes = [*uploaded_nodes, *list(inputs.get("reference_node_names") or [])]
            node_data = self._create_or_update_video_node(inputs, plan, left_nodes)
            video_url = self._extract_video_url(node_data)
            artifacts: list[str] = []

            output_path = inputs.get("output_path")
            if video_url and inputs.get("download_result", True) and output_path:
                out = Path(str(output_path))
                out.parent.mkdir(parents=True, exist_ok=True)
                urlretrieve(video_url, out)
                artifacts.append(str(out))

        except Exception as exc:
            return ToolResult(success=False, error=f"LibTV video generation failed: {exc}")

        data = {
            "provider": "libtv",
            "model": plan["model"],
            "prompt": inputs["prompt"],
            "operation": inputs.get("operation", "text_to_video"),
            "mode_type": plan["mode_type"],
            "node_name": plan["node_name"],
            "project_uuid": inputs.get("project_uuid"),
            "group": inputs.get("group"),
            "video_url": video_url,
            "libtv_node": node_data,
            "libtv_plan": plan,
            "output_path": artifacts[0] if artifacts else output_path,
            "format": "mp4" if artifacts else None,
        }
        return ToolResult(
            success=True,
            data=data,
            artifacts=artifacts,
            cost_usd=self.estimate_cost(inputs),
            duration_seconds=round(time.time() - start, 2),
            model=plan["model"],
        )

    def _build_plan(self, inputs: dict[str, Any], *, dry_run: bool) -> dict[str, Any]:
        operation = str(inputs.get("operation", "text_to_video"))
        reference_paths = self._reference_paths(inputs)
        mode_type = inputs.get("mode_type")
        if not mode_type:
            if operation == "image_to_video" and len(reference_paths) == 1:
                mode_type = "singleImage2video"
            elif reference_paths or inputs.get("reference_node_names"):
                mode_type = "mixed2video"
            else:
                mode_type = "text2video"

        node_name = str(
            inputs.get("node_name")
            or f"OpenMontage shot {time.strftime('%Y%m%d-%H%M%S')}"
        )
        model = str(inputs.get("model") or "Seedance 2.0 VIP")
        return {
            "node_name": node_name,
            "model": model,
            "mode_type": mode_type,
            "aspect_ratio": inputs.get("aspect_ratio", "16:9"),
            "resolution": inputs.get("resolution", "720p"),
            "duration": str(inputs.get("duration", "5")),
            "count": int(inputs.get("count", 1)),
            "enable_sound": "on" if inputs.get("enable_sound", True) else "off",
            "search_enabled": 1 if inputs.get("search_enabled", True) else 0,
            "reference_paths": reference_paths,
            "dry_run": dry_run,
        }

    def _reference_paths(self, inputs: dict[str, Any]) -> list[tuple[str, str]]:
        refs: list[tuple[str, str]] = []
        if inputs.get("reference_image_path"):
            refs.append(("image", str(inputs["reference_image_path"])))
        refs.extend(("image", str(p)) for p in inputs.get("reference_image_paths") or [])
        refs.extend(("video", str(p)) for p in inputs.get("reference_video_paths") or [])
        refs.extend(("audio", str(p)) for p in inputs.get("reference_audio_paths") or [])
        return refs

    def _base_scope_args(self, inputs: dict[str, Any]) -> list[str]:
        args: list[str] = []
        project_uuid = inputs.get("project_uuid") or os.environ.get("LIBTV_PROJECT_UUID")
        if project_uuid:
            args.extend(["-p", str(project_uuid)])
        if inputs.get("group"):
            args.extend(["-g", str(inputs["group"])])
        return args

    def _upload_reference_media(
        self,
        inputs: dict[str, Any],
        plan: dict[str, Any],
    ) -> list[str]:
        names: list[str] = []
        for index, (media_type, path) in enumerate(plan["reference_paths"], start=1):
            display_name = f"{plan['node_name']} ref {index}"
            cmd = [
                "libtv",
                "upload",
                display_name,
                *self._base_scope_args(inputs),
                "-t",
                media_type,
                "-f",
                path,
            ]
            result = self.run_command(cmd, timeout=300)
            parsed = self._parse_jsonish_stdout(result.stdout)
            names.append(str(parsed.get("name") or parsed.get("label") or display_name))
        return names

    def _create_or_update_video_node(
        self,
        inputs: dict[str, Any],
        plan: dict[str, Any],
        left_nodes: list[str],
    ) -> dict[str, Any]:
        exists = False
        if inputs.get("reuse_existing_node", True):
            exists = self._node_exists(inputs, plan["node_name"])

        if exists:
            cmd = ["libtv", "node", plan["node_name"], *self._base_scope_args(inputs)]
        else:
            cmd = ["libtv", "node", "create", plan["node_name"], *self._base_scope_args(inputs), "-t", "video"]

        for node in left_nodes:
            cmd.extend(["--left", node])

        cmd.extend(
            [
                "--prompt",
                str(inputs["prompt"]),
                "-s",
                f"model={plan['model']}",
                "-s",
                f"modeType={plan['mode_type']}",
                "-s",
                f"count={plan['count']}",
                "-s",
                f"ratio={plan['aspect_ratio']}",
                "-s",
                f"resolution={plan['resolution']}",
                "-s",
                f"duration={plan['duration']}",
                "-s",
                f"enableSound={plan['enable_sound']}",
                "-s",
                f"search_enabled={plan['search_enabled']}",
                "--run",
            ]
        )
        result = self.run_command(cmd, timeout=900)
        return self._parse_jsonish_stdout(result.stdout)

    def _node_exists(self, inputs: dict[str, Any], node_name: str) -> bool:
        cmd = ["libtv", "node", node_name, *self._base_scope_args(inputs)]
        try:
            self.run_command(cmd, timeout=60)
            return True
        except Exception:
            return False

    @staticmethod
    def _parse_jsonish_stdout(stdout: str) -> dict[str, Any]:
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        for line in reversed(lines):
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return {"raw_stdout": stdout}

    @staticmethod
    def _extract_video_url(node_data: dict[str, Any]) -> str | None:
        candidates: list[Any] = [
            node_data.get("url"),
            node_data.get("videoUrl"),
            node_data.get("outputUrl"),
        ]
        data = node_data.get("data")
        if isinstance(data, dict):
            candidates.extend([data.get("url"), data.get("videoUrl"), data.get("outputUrl")])
            results = data.get("results")
            if isinstance(results, list):
                for item in results:
                    if isinstance(item, dict):
                        candidates.extend([item.get("url"), item.get("videoUrl"), item.get("outputUrl")])

        for candidate in candidates:
            if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
                return candidate
            if isinstance(candidate, list):
                for item in candidate:
                    if isinstance(item, str) and item.startswith(("http://", "https://")):
                        return item
        return None

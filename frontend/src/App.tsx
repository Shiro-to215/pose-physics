import React, { useCallback, useEffect, useRef, useState } from "react";
import { Step1InputView } from "./components/Step1InputView";
import { Step2SmoothingView } from "./components/Step2SmoothingView";
import { Step3MetricsView } from "./components/Step3MetricsView";
import { TopBar, type WorkflowStep } from "./components/TopBar";
import type {
  CameraRole,
  PipelineConfig,
  SkeletonMeta,
  TrialAnnotations,
  VideoDescriptor,
} from "./types/api";

function isNormCandidateFile(p: string): boolean {
  const lower = p.toLowerCase();
  if (lower.endsWith(".npy")) return true;
  if (lower.endsWith(".npz") && !lower.endsWith("_pose.npz")) return true;
  return false;
}

export const App: React.FC = () => {
  const [bridgeReady, setBridgeReady] = useState<boolean>(
    Boolean(window.pywebview?.api)
  );
  const [step, setStep] = useState<WorkflowStep>(1);
  const [skeletonMeta, setSkeletonMeta] = useState<SkeletonMeta | null>(null);
  const [config, setConfig] = useState<PipelineConfig | null>(null);

  const [videos, setVideos] = useState<VideoDescriptor[]>([]);
  const [activeVideoDir, setActiveVideoDir] = useState("");
  const [normPath, setNormPath] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [resolveWarnings, setResolveWarnings] = useState<string[]>([]);
  const [annotationsByVideo, setAnnotationsByVideo] = useState<
    Record<string, TrialAnnotations>
  >({});

  const [dragTarget, setDragTarget] = useState<"video" | "norm" | null>(null);
  const dropTargetRef = useRef<"video" | "norm" | null>(null);

  useEffect(() => {
    if (window.pywebview?.api) {
      setBridgeReady(true);
      return;
    }
    const handler = () => setBridgeReady(true);
    window.addEventListener("pywebviewready", handler);
    return () => window.removeEventListener("pywebviewready", handler);
  }, []);

  useEffect(() => {
    if (!bridgeReady || !window.pywebview?.api) return;
    const api = window.pywebview.api;
    Promise.all([
      api.get_skeleton_meta(),
      api.get_default_config(),
      api.get_default_output_dir(),
    ])
      .then(([skel, defCfg, defOut]) => {
        setSkeletonMeta(skel);
        setConfig(defCfg);
        setOutputDir(defOut);
      })
      .catch(() => undefined);
  }, [bridgeReady]);

  // Keep activeVideoDir pointed at an enabled video
  useEffect(() => {
    const enabled = videos.filter((v) => v.enabled);
    if (enabled.length === 0) {
      if (activeVideoDir !== "") setActiveVideoDir("");
      return;
    }
    if (!enabled.some((v) => v.pose_dir === activeVideoDir)) {
      setActiveVideoDir(enabled[0].pose_dir);
    }
  }, [videos, activeVideoDir]);

  const handleAddVideoPaths = useCallback(async (paths: string[]) => {
    if (!window.pywebview?.api || paths.length === 0) return;
    const res = await window.pywebview.api.resolve_video_paths(paths);
    if (res.warnings.length > 0) {
      setResolveWarnings(res.warnings);
    } else {
      setResolveWarnings([]);
    }
    if (res.videos.length > 0) {
      setVideos((prev) => {
        const merged = new Map<string, VideoDescriptor>();
        for (const v of prev) merged.set(v.pose_dir, v);
        for (const v of res.videos) {
          if (!merged.has(v.pose_dir)) {
            merged.set(v.pose_dir, v);
          }
        }
        return Array.from(merged.values());
      });
      setAnnotationsByVideo((prev) => {
        const next = { ...prev };
        for (const v of res.videos) {
          if (!next[v.pose_dir]) {
            next[v.pose_dir] = {
              camera_role: v.inferred_role ?? "takeoff",
              events: [],
              steps: [],
              crop_range: null,
            };
          }
        }
        return next;
      });
    }
  }, []);

  // Track drag target and listen for native pywebview D&D path notifications
  useEffect(() => {
    const onDragOver = (e: DragEvent) => {
      e.preventDefault();
      const el = (e.target as HTMLElement | null)?.closest("[data-drop-target]");
      const attr = el?.getAttribute("data-drop-target");
      const target = attr === "norm" ? "norm" : attr === "video" ? "video" : null;
      dropTargetRef.current = target;
      setDragTarget(target);
    };

    const onDragLeave = (e: DragEvent) => {
      if (e.clientX === 0 && e.clientY === 0) {
        dropTargetRef.current = null;
        setDragTarget(null);
      }
    };

    const onDrop = () => {
      setDragTarget(null);
    };

    const onNativeDrop = (ev: Event) => {
      const detail = (ev as CustomEvent<{ paths?: string[] }>).detail;
      const paths = detail?.paths ?? [];
      setDragTarget(null);
      if (paths.length === 0) return;

      const currentTarget = dropTargetRef.current;
      dropTargetRef.current = null;

      if (currentTarget === "norm") {
        const normFile = paths.find((p) => /\.(npz|npy)$/i.test(p));
        if (normFile) setNormPath(normFile);
        return;
      }

      const normFiles = paths.filter(isNormCandidateFile);
      const videoCandidates = paths.filter((p) => !isNormCandidateFile(p));
      if (normFiles.length > 0) {
        setNormPath(normFiles[0]);
      }
      if (videoCandidates.length > 0) {
        void handleAddVideoPaths(videoCandidates);
      }
    };

    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    window.addEventListener("pywebview-files-dropped", onNativeDrop);
    return () => {
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
      window.removeEventListener("pywebview-files-dropped", onNativeDrop);
    };
  }, [handleAddVideoPaths]);

  const handleConvertUnifiedNpz = async (
    calibPath: string | null,
    homoPath: string,
    outPath: string
  ) => {
    if (!window.pywebview?.api) return;
    await window.pywebview.api.convert_to_unified_npz(
      calibPath,
      homoPath,
      outPath
    );
  };

  if (!config) {
    return (
      <div
        className="app-shell"
        style={{
          alignItems: "center",
          justifyContent: "center",
          color: "var(--ink-muted)",
        }}
      >
        ワークベンチを初期化しています...
      </div>
    );
  }

  const enabledVideos = videos.filter((v) => v.enabled);
  const canProceed = enabledVideos.length > 0 && Boolean(normPath.trim());

  return (
    <div className="app-shell">
      <TopBar
        step={step}
        canProceed={canProceed}
        onStepChange={(next) => {
          if (next === 1 || canProceed) setStep(next);
        }}
      />

      {step === 1 && (
        <Step1InputView
          videos={videos}
          normPath={normPath}
          config={config}
          annotationsByVideo={annotationsByVideo}
          onUpdateVideoRole={(poseDir, role: CameraRole) =>
            setAnnotationsByVideo((prev) => ({
              ...prev,
              [poseDir]: {
                ...(prev[poseDir] ?? { events: [], steps: [], crop_range: null }),
                camera_role: role,
              },
            }))
          }
          dragTarget={dragTarget}
          resolveWarnings={resolveWarnings}
          onDismissWarnings={() => setResolveWarnings([])}
          onAddVideoPaths={handleAddVideoPaths}
          onToggleVideo={(poseDir, enabled) =>
            setVideos((prev) =>
              prev.map((v) => (v.pose_dir === poseDir ? { ...v, enabled } : v))
            )
          }
          onToggleAllVideos={(enabled) =>
            setVideos((prev) => prev.map((v) => ({ ...v, enabled })))
          }
          onRemoveVideo={(poseDir) =>
            setVideos((prev) => prev.filter((v) => v.pose_dir !== poseDir))
          }
          onClearVideos={() => {
            setVideos([]);
            setResolveWarnings([]);
          }}
          onNormPathChange={setNormPath}
          onConfigChange={setConfig}
          onConvertUnifiedNpz={handleConvertUnifiedNpz}
          onNextStep={() => setStep(2)}
        />
      )}

      {step === 2 && (
        <Step2SmoothingView
          videos={videos}
          activeVideoDir={activeVideoDir}
          onSelectActiveVideo={setActiveVideoDir}
          normPath={normPath}
          config={config}
          onConfigChange={setConfig}
          skeletonMeta={skeletonMeta}
          onBackStep={() => setStep(1)}
          onNextStep={() => setStep(3)}
        />
      )}

      {step === 3 && (
        <Step3MetricsView
          videos={videos}
          activeVideoDir={activeVideoDir}
          onSelectActiveVideo={setActiveVideoDir}
          normPath={normPath}
          outputDir={outputDir}
          onOutputDirChange={setOutputDir}
          config={config}
          onConfigChange={setConfig}
          skeletonMeta={skeletonMeta}
          annotationsByVideo={annotationsByVideo}
          onUpdateAnnotations={(poseDir, ann) =>
            setAnnotationsByVideo((prev) => ({ ...prev, [poseDir]: ann }))
          }
          onBackStep={() => setStep(2)}
        />
      )}
    </div>
  );
};

export default App;

export type InterpolationMethod = "linear" | "cubic";
export type GroundYMode = "auto_ankle_p5" | "board_origin" | "manual";
export type TimeZeroMode = "video_start" | "detection_start" | "custom_frame";
export type SmoothingMethod =
  | "butterworth"
  | "critically_damped"
  | "weighted_whittaker"
  | "rts_kalman"
  | "savgol"
  | "moving_average"
  | "none";
export type DiffMethod = "central" | "savgol";
export type SvgLayout = "individual" | "stacked" | "both";
export type SvgStylePreset = "poster" | "paper";
export type SvgFontType = "none" | "path";
export type CameraRole = "approach" | "takeoff" | "flight";

export interface LongJumpEvent {
  key: string;
  label: string;
  frame: number;
}

export interface StepContact {
  frame: number;
  foot: "L" | "R";
}

export interface TrialAnnotations {
  camera_role: CameraRole;
  events: LongJumpEvent[];
  steps: StepContact[];
  crop_range: [number, number] | null;
}

export interface ApproachStepRow {
  step_index: number;
  foot: "L" | "R";
  start_frame: number;
  end_frame: number;
  start_time_sec: number;
  end_time_sec: number;
  duration_s: number;
  step_length_m: number | null;
  vx_mean_mps: number | null;
  vx_max_mps: number | null;
  vx_at_contact_mps: number | null;
  delta_vx_mps: number | null;
}

export interface EventSnapshotRow {
  key: string;
  label: string;
  frame: number;
  time_sec: number;
  values: Record<string, number | null>;
}

export interface LongJumpAnalysisPayload {
  camera_role: CameraRole;
  approach_summary: {
    step_count?: number;
    peak_step_vx_mps?: number | null;
    final_step_vx_mps?: number | null;
    mean_step_length_m?: number | null;
  };
  step_rows: ApproachStepRow[];
  takeoff_summary: {
    contact_time_ms?: number | null;
    takeoff_leg?: string;
    vx_td_mps?: number | null;
    vx_to_mps?: number | null;
    delta_vx_mps?: number | null;
    vy_td_mps?: number | null;
    vy_to_mps?: number | null;
    delta_vy_mps?: number | null;
    takeoff_angle_deg?: number | null;
    knee_angle_td_deg?: number | null;
    knee_angle_min_deg?: number | null;
    knee_angle_to_deg?: number | null;
    trunk_lean_td_deg?: number | null;
    trunk_lean_to_deg?: number | null;
  };
  flight_summary: {
    flight_time_s?: number | null;
    apex_height_m?: number | null;
    landing_knee_angle_deg?: number | null;
    landing_reach_m?: number | null;
    landing_trunk_lean_deg?: number | null;
  };
  event_snapshots: EventSnapshotRow[];
}

export interface PreprocessConfig {
  min_score: number;
  max_flip_px: number;
  max_jump_px: number;
  edge_margin_px: number;
  max_gap_frames: number;
  interpolation: InterpolationMethod;
}

export interface NormalizeConfig {
  use_undistort: boolean;
  auto_flip_x_forward: boolean;
  ground_y_mode: GroundYMode;
  manual_ground_y_m: number;
  time_zero_mode: TimeZeroMode;
  time_zero_frame: number;
}

export interface SmoothingConfig {
  method: SmoothingMethod;
  cutoff_hz: number;
  order: number;
  window_ms: number;
  polyorder: number;
  diff_method: DiffMethod;
  winter_correction: boolean;
  hampel_enabled: boolean;
  hampel_window_ms: number;
  hampel_n_sigma: number;
  use_body_group_cutoffs: boolean;
  group_cutoffs_hz: {
    trunk: number;
    mid: number;
    distal: number;
  };
  whittaker_order: number;
  whittaker_robust: boolean;
  whittaker_auto_gcv: boolean;
  kalman_adaptive: boolean;
  bone_length_reg: boolean;
  bone_length_weight: number;
}

export interface MetricSpec {
  id: string;
  metric_type: "three_point_angle" | "point_velocity" | string;
  label: string;
  enabled: boolean;
  params: Record<string, unknown>;
}

export interface SvgExportConfig {
  layout: SvgLayout;
  style_preset: SvgStylePreset;
  fonttype: SvgFontType;
  show_raw: boolean;
  show_interpolated_style: boolean;
  comparison_filters: SmoothingConfig[];
}

export interface PipelineConfig {
  preset_name: string;
  preprocess: PreprocessConfig;
  normalize: NormalizeConfig;
  smoothing: SmoothingConfig;
  metrics: MetricSpec[];
  svg: SvgExportConfig;
}

export interface VideoDescriptor {
  id: string;
  pose_dir: string;
  camera_id: string;
  session_id: string;
  fps: number;
  image_size: [number, number];
  total_frames: number;
  enabled: boolean;
  inferred_role?: CameraRole;
}

export interface ResolveVideosResponse {
  videos: VideoDescriptor[];
  warnings: string[];
}

export interface TrialMeta {
  trial_id: string;
  camera_id: string;
  session_id: string;
  pose_dir: string;
  fps: number;
  image_size: [number, number];
  total_frames: number;
  active_start: number;
  active_end: number;
}

export interface VirtualPointMeta {
  name: string;
  label_ja: string;
  sources: [string, string];
}

export interface ReferenceAxisMeta {
  name: string;
  label_ja: string;
}

export interface SkeletonMeta {
  model_name: string;
  keypoint_names: string[];
  keypoint_names_ja: string[];
  virtual_points: VirtualPointMeta[];
  virtual_point_names: string[];
  reference_axes: ReferenceAxisMeta[];
  skeleton_edges: [number, number][];
}

export interface PresetItem {
  name: string;
  label: string;
  builtin: string;
}

export interface SmoothingPresetPayload {
  preset_name: string;
  smoothing: SmoothingConfig;
  show_raw: boolean;
  comparison_filters: SmoothingConfig[];
}

export interface MetricsPresetPayload {
  preset_name: string;
  metrics: MetricSpec[];
  svg: Pick<
    SvgExportConfig,
    "layout" | "style_preset" | "fonttype" | "show_interpolated_style"
  >;
}

export interface SegmentQc {
  name: string;
  label_ja: string;
  median_m: number | null;
  cv_pct: number | null;
  early_m: number | null;
  mid_m: number | null;
  late_m: number | null;
}

export interface QualityReport {
  resolution_match: boolean;
  pose_image_size: [number, number];
  norm_image_size: [number, number];
  total_frames: number;
  active_start_frame: number;
  active_end_frame: number;
  active_frame_count: number;
  interpolation_ratio_pct: number;
  jump_outlier_count: number;
  edge_excluded_count: number;
  projective_w_min: number | null;
  projective_w_max: number | null;
  x_flipped: boolean;
  ground_y_offset_m: number;
  segments: SegmentQc[];
  status: "ok" | "warn" | "error";
  warnings: string[];
}

export interface NormalizationInspectResponse {
  trial_meta: TrialMeta;
  qc: QualityReport | null;
}

export interface PreviewMetricsSummary {
  pos_rms_mm: number | null;
  vx_max_mps: number | null;
  vy_max_mps: number | null;
  acc_jitter: number | null;
}

export interface MidHipCurve {
  label: string;
  x_m: (number | null)[];
  y_m: (number | null)[];
  vx_mps: (number | null)[];
  vy_mps: (number | null)[];
  metrics?: PreviewMetricsSummary;
}

export interface GroupCutoffRecommendation {
  winter_hz: number | null;
  challis_hz: number | null;
}

export interface ResidualAnalysisPayload {
  cutoffs_hz: number[];
  rms_x_mm: number[];
  rms_y_mm: number[];
  rms_total_mm: number[];
  recommended_hz: number | null;
  recommended_hz_x?: number | null;
  recommended_hz_y?: number | null;
  noise_line_slope: number | null;
  noise_line_intercept_mm: number | null;
  noise_line_r2?: number | null;
  challis_scores?: number[];
  challis_recommended_hz?: number | null;
  group_recommendations?: Record<"trunk" | "mid" | "distal", GroupCutoffRecommendation>;
}

export interface SmoothingPreviewResponse {
  trial_meta: TrialMeta;
  target_point: string;
  target_label_ja: string;
  time_axis_sec: number[];
  frames: number[];
  interpolated_mask: boolean[];
  raw: MidHipCurve;
  primary: MidHipCurve;
  comparisons: MidHipCurve[];
  residual_analysis?: ResidualAnalysisPayload;
  qc: QualityReport | null;
}

export interface MetricSeriesPayload {
  key: string;
  label: string;
  unit: string;
  values: (number | null)[];
  raw_values: (number | null)[];
  interpolated_mask: boolean[];
  comparison_values: Record<string, (number | null)[]>;
}

export interface MetricResultPayload {
  spec_id: string;
  metric_type: string;
  label: string;
  overlay_meta: Record<string, unknown>;
  summary: Record<string, unknown>;
  series: MetricSeriesPayload[];
}

export interface AnalysisResponse {
  trial_meta: TrialMeta;
  time_axis_sec: number[];
  frames: number[];
  stick_figure: {
    xy_m: ([number | null, number | null] | null)[][];
    valid_mask: boolean[][];
    interpolated_mask: boolean[][];
    skeleton_edges: [number, number][];
    bounds_m: { xmin: number; xmax: number; ymin: number; ymax: number };
  };
  metrics: MetricResultPayload[];
  qc: QualityReport | null;
  annotations?: TrialAnnotations | null;
  long_jump?: LongJumpAnalysisPayload | null;
}

export interface ExportResponse {
  ok: boolean;
  output_dir: string;
  files: {
    svgs: string[];
    csvs: string[];
    meta: string[];
  };
}

export interface BatchRow {
  trial_id: string;
  pose_dir: string;
  session_id?: string;
  camera_id?: string;
  fps?: number;
  total_frames?: number;
  active_frames?: number;
  interpolation_ratio_pct?: number;
  jump_outlier_count?: number;
  edge_excluded_count?: number;
  seg_left_shank_cv_pct?: number | null;
  seg_right_shank_cv_pct?: number | null;
  status: "ok" | "warn" | "error";
  warnings?: string;
  svg_count?: number;
  error?: string;
  lj_role?: string;
  lj_step_count?: number | null;
  lj_peak_step_vx_mps?: number | null;
  lj_final_step_vx_mps?: number | null;
  lj_contact_time_ms?: number | null;
  lj_vx_td_mps?: number | null;
  lj_vx_to_mps?: number | null;
  lj_vy_to_mps?: number | null;
  lj_takeoff_angle_deg?: number | null;
  lj_apex_height_m?: number | null;
  lj_flight_time_s?: number | null;
  lj_landing_reach_m?: number | null;
  [key: string]: unknown;
}

export interface BatchStatus {
  running: boolean;
  done: number;
  total: number;
  current_trial: string;
  rows: BatchRow[];
  output_dir: string;
  error: string | null;
}

export interface PywebviewApi {
  pick_pose_folder(): Promise<string | null>;
  pick_batch_root(): Promise<string | null>;
  pick_output_dir(): Promise<string | null>;
  pick_norm_file(): Promise<string | null>;
  pick_calib_file(): Promise<string | null>;
  pick_save_npz_file(): Promise<string | null>;
  get_skeleton_meta(): Promise<SkeletonMeta>;
  get_default_config(): Promise<PipelineConfig>;
  get_default_output_dir(): Promise<string>;
  list_presets(): Promise<PresetItem[]>;
  save_preset(name: string, config: PipelineConfig): Promise<PresetItem[]>;
  load_preset(name: string): Promise<PipelineConfig>;
  list_smoothing_presets(): Promise<PresetItem[]>;
  save_smoothing_preset(
    name: string,
    payload: SmoothingPresetPayload
  ): Promise<PresetItem[]>;
  load_smoothing_preset(name: string): Promise<SmoothingPresetPayload>;
  delete_smoothing_preset(name: string): Promise<PresetItem[]>;
  list_metrics_presets(): Promise<PresetItem[]>;
  save_metrics_preset(
    name: string,
    payload: MetricsPresetPayload
  ): Promise<PresetItem[]>;
  load_metrics_preset(name: string): Promise<MetricsPresetPayload>;
  delete_metrics_preset(name: string): Promise<PresetItem[]>;
  resolve_video_paths(paths: string[]): Promise<ResolveVideosResponse>;
  inspect_normalization(
    poseDir: string,
    normPath: string,
    config: PipelineConfig
  ): Promise<NormalizationInspectResponse>;
  preview_smoothing(
    poseDir: string,
    normPath: string,
    config: PipelineConfig,
    targetPoint?: string
  ): Promise<SmoothingPreviewResponse>;
  convert_to_unified_npz(
    calibPath: string | null,
    homoPath: string,
    outPath: string
  ): Promise<{ ok: boolean; output_path: string }>;
  detect_long_jump_events(
    poseDir: string,
    normPath: string,
    config: PipelineConfig,
    cameraRole?: CameraRole | null,
    stepMethod?: "ankle_y_min" | "zeni"
  ): Promise<TrialAnnotations>;
  analyze_trial(
    poseDir: string,
    normPath: string,
    config: PipelineConfig,
    annotations?: TrialAnnotations | null
  ): Promise<AnalysisResponse>;
  export_trial(
    poseDir: string,
    normPath: string,
    config: PipelineConfig,
    outputDir: string | null,
    annotations?: TrialAnnotations | null
  ): Promise<ExportResponse>;
  start_batch(
    batchRoot: string,
    normPath: string,
    config: PipelineConfig,
    outputDir: string | null
  ): Promise<{ started: boolean; output_dir?: string; reason?: string }>;
  start_batch_videos(
    poseDirs: string[],
    normPath: string,
    config: PipelineConfig,
    outputDir: string | null,
    annotationsByVideo?: Record<string, TrialAnnotations> | null,
    defaultCameraRole?: CameraRole | null
  ): Promise<{ started: boolean; output_dir?: string; reason?: string }>;
  get_batch_status(): Promise<BatchStatus>;
}

declare global {
  interface Window {
    pywebview?: {
      api: PywebviewApi;
    };
  }
}

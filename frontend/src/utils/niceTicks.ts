export interface NiceAxisResult {
  min: number;
  max: number;
  step: number;
  ticks: number[];
  hasZeroLine: boolean;
}

export interface NiceAxisOptions {
  targetTicks?: number;
  includeZeroIfNear?: boolean;
  isTime?: boolean;
}

function niceStep(rawStep: number): number {
  if (!Number.isFinite(rawStep) || rawStep <= 0) return 1;
  const exp = Math.floor(Math.log10(rawStep));
  const mag = Math.pow(10, exp);
  const norm = rawStep / mag;
  let base = 10;
  if (norm <= 1.0) base = 1;
  else if (norm <= 2.0) base = 2;
  else if (norm <= 2.5) base = 2.5;
  else if (norm <= 5.0) base = 5;
  return base * mag;
}

export function computeNiceAxis(
  rawMin: number,
  rawMax: number,
  options: NiceAxisOptions = {}
): NiceAxisResult {
  const {
    targetTicks = 5,
    includeZeroIfNear = true,
    isTime = false,
  } = options;

  let lo = Number.isFinite(rawMin) ? rawMin : 0;
  let hi = Number.isFinite(rawMax) ? rawMax : 1;
  if (hi < lo) {
    const tmp = lo;
    lo = hi;
    hi = tmp;
  }

  const rawSpan = hi - lo;
  if (rawSpan < 1e-9) {
    if (Math.abs(lo) < 1e-9) {
      lo = 0;
      hi = 1;
    } else if (lo > 0) {
      lo = includeZeroIfNear && !isTime && lo <= 1.0 ? 0 : lo - 0.5;
      hi = hi + 0.5;
    } else {
      lo = lo - 0.5;
      hi = includeZeroIfNear && !isTime && Math.abs(hi) <= 1.0 ? 0 : hi + 0.5;
    }
  } else if (includeZeroIfNear && !isTime) {
    if (lo > 0 && lo <= 0.35 * rawSpan) {
      lo = 0;
    } else if (hi < 0 && Math.abs(hi) <= 0.35 * rawSpan) {
      hi = 0;
    }
  }

  const span = Math.max(1e-9, hi - lo);
  const step = niceStep(span / Math.max(2, targetTicks - 1));

  // Anchor ticks to multiples of step (passing through 0)
  const kMin = Math.abs(lo) < 1e-12 ? 0 : Math.floor(lo / step + 1e-9);
  const kMax = Math.abs(hi) < 1e-12 ? 0 : Math.ceil(hi / step - 1e-9);
  const safeKMax = kMax <= kMin ? kMin + 1 : kMax;

  const ticks: number[] = [];
  for (let k = kMin; k <= safeKMax; k++) {
    const val = Math.abs(k * step) < 1e-12 ? 0 : Number((k * step).toPrecision(10));
    ticks.push(val);
  }

  const axisMin = ticks[0];
  const axisMax = ticks[ticks.length - 1];
  const hasZeroLine = !isTime && axisMin <= 1e-12 && axisMax >= -1e-12;

  return {
    min: axisMin,
    max: axisMax,
    step,
    ticks,
    hasZeroLine,
  };
}

export function formatNiceTick(val: number, step: number): string {
  if (Math.abs(val) < 1e-12) return "0";
  const exp = Math.floor(Math.log10(Math.abs(step)));
  let decimals = Math.max(0, -exp);
  // Handle 2.5 * 10^k which needs one extra decimal place
  const scaled = step / Math.pow(10, exp);
  if (Math.abs(scaled - 2.5) < 0.05) {
    decimals += 1;
  }
  decimals = Math.min(4, decimals);
  return val.toFixed(decimals);
}

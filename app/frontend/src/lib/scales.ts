/**
 * Scale helpers for the hand-drawn SVG charts.
 *
 * Extracted from the page components so the geometry can be tested. These
 * functions are where a chart silently lies: an off-by-one in a domain, or a
 * linear scale used where a log scale is needed, produces a picture that looks
 * fine and misrepresents the data.
 */

/**
 * Map a value onto a pixel position using a logarithmic scale.
 *
 * Odds ratios need a log axis: OR 2 and OR 0.5 are the same effect size in
 * opposite directions, and only a log scale places them equidistant from the
 * null line at 1.
 */
export function logScale(
  value: number,
  domain: [number, number],
  range: [number, number],
): number {
  const [min, max] = domain;
  const [start, end] = range;
  const span = Math.log(max) - Math.log(min);
  if (span === 0) return start;
  return start + ((Math.log(value) - Math.log(min)) / span) * (end - start);
}

/** Map a value onto a pixel position using a linear scale. */
export function linearScale(
  value: number,
  domain: [number, number],
  range: [number, number],
): number {
  const [min, max] = domain;
  const [start, end] = range;
  if (max === min) return start;
  return start + ((value - min) / (max - min)) * (end - start);
}

/**
 * Round a maximum up to a readable axis ceiling.
 *
 * Charts whose axis stops exactly at the largest data point leave the top
 * marker touching the frame, and give the reader no headroom to judge it
 * against.
 */
export function axisCeiling(peak: number, step = 5): number {
  if (!Number.isFinite(peak) || peak <= 0) return step;
  return Math.ceil(peak / step) * step;
}

/** Evenly spaced x positions for `count` categorical points across a range. */
export function categoryPositions(count: number, range: [number, number]): number[] {
  const [start, end] = range;
  if (count <= 1) return [start];
  return Array.from({ length: count }, (_, i) => start + (i * (end - start)) / (count - 1));
}

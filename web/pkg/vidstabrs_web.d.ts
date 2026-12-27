/* tslint:disable */
/* eslint-disable */

/**
 * Parse a `VID.STAB 1` `.trf` file, compute raw & smoothed camera trajectories,
 * and return structured JSON for browser visualization.
 */
export function analyze_trf_json(trf_text: string, width: number, height: number, smoothing: number, opt_algo: number, opt_zoom: number, max_shift: number): string;

/**
 * Run Pass 1 local motion detection between two RGBA canvas frames.
 */
export function detect_motion_rgba_json(prev_rgba: Uint8Array | number[], curr_rgba: Uint8Array | number[], width: number, height: number, shakiness: number, accuracy: number, contrast_threshold: number): string;

/**
 * Return the `vidstabrs` engine version.
 */
export function version(): string;

/**
 * Run Pass 2 affine warp directly on an RGBA buffer in WebAssembly.
 */
export function warp_rgba(src_rgba: Uint8Array | number[], width: number, height: number, tx: number, ty: number, alpha: number, zoom: number, interpol: number, crop_black: boolean): Uint8Array;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly analyze_trf_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly detect_motion_rgba_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number, number];
    readonly version: () => [number, number];
    readonly warp_rgba: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number, number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;

// Copyright (c) 2026 SVWebo (https://github.com/SVWebo). MIT licence, see README.
// Turns basalt-bench --community runs (docs/ampere-community/index.json, built by
// tools/build_ampere_bench_index.py, or the run files themselves) into the same flat rows
// as bench-md.js, so the page can show both. Works in the browser and in Node.
(function (root) {
  'use strict';

  // bench-md.js normalises GPU names; in Node it is required, in the browser it is loaded first
  const BenchMd = root.BenchMd || (typeof require === 'function' ? require('./bench-md.js') : null);
  const gpuName = (s) => {
    const n = BenchMd ? BenchMd.normGpu(s) : '';
    return n || String(s || '').replace(/^NVIDIA\s+/i, '').replace(/^GeForce\s+/i, '').trim() || 'GPU not stated';
  };

  // "--drafter mtp --spec 8" -> "MTP"; the preset's own choice is "default"
  function drafterOf(args) {
    const m = String(args || '').match(/--drafter[ =](\S+)/);
    if (!m) return '';
    const d = m[1].toLowerCase();
    return d === 'dflash2' ? 'DFlash 2' : d === 'dflash' ? 'DFlash' : d === 'mtp' ? 'MTP' : m[1];
  }

  // One run (an index.json entry, or a run file plus its path) -> one row.
  function row(run, link) {
    const gpus = Array.isArray(run.gpus) ? run.gpus : [];
    const names = gpus.map((g) => gpuName(g.name));
    const same = names.length > 1 && names.every((n) => n === names[0]);
    const label = !names.length ? 'GPU not stated' : names.length === 1 ? names[0] : same ? `${names.length}× ${names[0]}` : names.join(' + ');
    const g0 = gpus[0] || {};
    const r = {
      id: 'community#' + (run.id || run.path || Math.random()),
      legacy: false,
      set: run.preset || 'community-1',
      engine: 'Basalt-Ampere',
      version: run.engine_version || '',
      commit: run.commit || '',
      date: run.date || '',
      model: run.model || '',
      quant: run.quant || '',
      kv: run.kv || '',
      drafter: drafterOf(run.engine_args),
      gpu_label: label,
      gpus: gpus.length || 1,
      gpu_list: gpus,
      power_w: g0.power_w ?? null,
      vram_gb: g0.vram_gib ?? null,
      os: run.os || '',
      cpu: run.cpu || '',
      ram_gib: run.ram_gib ?? null,
      ram_gbps: run.ram_gbps ?? null,
      prefill_16k: run.prefill_16k_tps ?? null,
      prefill_64k: run.prefill_64k_tps ?? null,
      dec_all: run.decode_tps ?? null,
      dec_chat: run.decode_conv_tps ?? null,
      dec_struct: run.decode_struct_tps ?? null,
      dec_prose: run.decode_prose_tps ?? null,
      acc_conv: run.accept_conv_pct ?? null,
      acc_struct: run.accept_struct_pct ?? null,
      acc_prose: run.accept_prose_pct ?? null,
      dl_conv: run.draft_len_conv ?? null,
      dl_struct: run.draft_len_struct ?? null,
      dl_prose: run.draft_len_prose ?? null,
      engine_args: run.engine_args || '',
      notes: run.notes || '',
      contributor: run.submitter || '',
      path: run.path || '',
      link: link && run.path ? link + run.path : '',
      flags: run.engine_args || '',
      note: run.notes || '',
      section: '',
      extra: {},
    };
    r.key = [r.model, r.quant].filter(Boolean).join(' · ');
    return r;
  }

  // index.json -> rows; a bare list of run files works too.
  function parse(json, link) {
    const runs = Array.isArray(json) ? json : (json && Array.isArray(json.runs) ? json.runs : []);
    return { rows: runs.filter((x) => x && typeof x === 'object').map((x) => row(x, link)), preset: json && json.preset };
  }

  const api = { parse, row, drafterOf };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.BenchCommunity = api;
})(this);

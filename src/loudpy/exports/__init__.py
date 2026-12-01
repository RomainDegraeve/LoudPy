"""
Exports: any quantity or field, on any place or several, at any entries, written as asked, into one file or
several (docs: Results ▸ Exports).

    spec = lp.ExportSpec(items=[{"quantity": "displacement", "component": "z"}],
                         places=[{"kind": "on", "name": ["cone", "dustcap"]}], values="db/phase", format="CSV")
    spec.write(res, "exports")          the files
    spec.gather(res)                    the lp.Table(s) they hold
    lp.exports.options(res, spec)       the choices that work, and why the others do not
    lp.exports.preview(res, spec)       the first rows as written
    lp.exports.every_export(res)        an export of each kind these results offer
    lp.exports.presets(res)             ready-made exports (FRD, ZMA, mode table, ParaView series, whole result)
    lp.exports.whole(res, "PVD")        every field at every entry (res.export(path) by its suffix)

Layers: ExportSpec (plain data) → gather (the plot pipeline: loudpy.plot) → lp.Table (loudpy.results.table) →
a format (loudpy.results.formats: they say what they can write) → files, read back by lp.read_table.
"""
from loudpy.exports.spec import EXPORT_VALUES, SPLITS, ExportSpec
from loudpy.exports.gather import gather, item_label, place_label
from loudpy.exports.options import every_export, options, preview
from loudpy.exports.presets import presets, whole, write_whole
from loudpy.exports.spec import write_kept
from loudpy import hooks as _hooks

_hooks.register("whole_export", write_whole)                          # (Results.export)
_hooks.register("export_spec", write_kept)                            # (lp.plot.export_spec, save_plots)

__all__ = ["ExportSpec", "EXPORT_VALUES", "SPLITS", "gather", "options", "preview", "every_export", "presets", "whole", "item_label",
           "place_label"]

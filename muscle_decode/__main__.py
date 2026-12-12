"""Launch the in-memory viewer from an approved graphical session."""

import argparse
import logging
import os
from pathlib import Path
import sys
import warnings


def main():
    parser = argparse.ArgumentParser(description="Revisión de contornos de muslo con MuscleMap.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cases-root", type=Path)
    source.add_argument("--development-series-dir", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=("development", "evaluation"), default="development")
    parser.add_argument("--expert-npz", type=Path)
    parser.add_argument("--gpu-check", action="store_true",
                        help="Comprueba lectura e inferencia CUDA sin abrir el visor.")
    args = parser.parse_args()
    if args.gpu_check and args.mode != "development":
        parser.error("--gpu-check solo se admite en desarrollo.")
    if args.mode == "evaluation" and args.development_series_dir is not None:
        parser.error("La evaluación requiere --cases-root.")
    if (args.mode == "evaluation") != (args.expert_npz is not None):
        parser.error("La evaluación requiere --expert-npz, reservado para ese modo.")

    os.environ["CUDA_CACHE_DISABLE"] = "1"
    sys.dont_write_bytecode = True
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    if sys.platform == "linux":
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    try:
        from .dicom import DecodeError, discover, read_pixels
    except ImportError:
        print("Faltan dependencias de Python para abrir la serie.", file=sys.stderr)
        return 1
    try:
        if not args.gpu_check:
            import tkinter as tk
            from tkinter import messagebox

            try:
                root = tk.Tk()
            except tk.TclError:
                raise DecodeError("No hay una pantalla gráfica disponible para el visor.") from None

            def show_callback_error(_type, _value, _trace):
                messagebox.showerror("Muscle Decode", "El visor no pudo completar la acción.", parent=root)

            root.report_callback_exception = show_callback_error
        config = args.config or args.weights.with_suffix(".json")
        if not args.weights.is_file() or not config.is_file():
            raise DecodeError("Faltan los pesos locales de MuscleMap o su JSON asociado.")
        stacks, rejected = discover(args.cases_root, args.mode, args.development_series_dir)
        if args.gpu_check:
            from .segmentation import MuscleMap

            if len(stacks) != 1:
                raise DecodeError("La carpeta contiene varias series compatibles. Seleccionad una en el visor.")
            stack = stacks[0]
            slc = stack.slices[stack.midpoint]
            pixels, _ = read_pixels(slc)
            MuscleMap(args.weights, config).predict(pixels, slc.affine_ras(stack.step))
            print("Comprobación CUDA completada. Falta la revisión visual de los contornos.")
            return 0

        from .evaluation import find_reference_slice, read_reference
        from .viewer import Viewer

        reference = read_reference(args.expert_npz) if args.expert_npz else None
        target = find_reference_slice(stacks, reference) if reference else None
        viewer = Viewer(root, stacks, rejected, args.weights, config, reference, target)
        try:
            root.mainloop()
        finally:
            viewer.close()
    except DecodeError as error:
        print(str(error), file=sys.stderr)
        return 1
    except ImportError:
        print("Faltan dependencias. Comprobad el entorno Python.", file=sys.stderr)
        return 1
    except Exception:
        if args.gpu_check:
            print("Falló la comprobación. Revisad el códec DICOM, CUDA y la compatibilidad del modelo.",
                  file=sys.stderr)
        else:
            print("No se pudo abrir la serie. Comprobad el acceso a los originales y al entorno.",
                  file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

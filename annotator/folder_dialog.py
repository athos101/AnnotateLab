"""Abre o seletor de pastas nativo e imprime o caminho escolhido.

Roda em um processo separado: o Tk exige a thread principal, e as views do
Django não rodam nela.
"""
import os
import sys
import tkinter
from tkinter import filedialog


def main():
    initial = sys.argv[1] if len(sys.argv) > 1 else ''
    root = tkinter.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askdirectory(
        parent=root,
        title='Escolher pasta de imagens',
        initialdir=initial if os.path.isdir(initial) else None,
        mustexist=True,
    )
    root.destroy()
    if path:
        sys.stdout.buffer.write(os.path.normpath(path).encode('utf-8'))


if __name__ == '__main__':
    main()

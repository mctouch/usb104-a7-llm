# Third-party components

The files below are not covered by this repository's `LICENSE`; each keeps its own.

## PicoRV32 (`rtl/vendor/picorv32.v`)

From https://github.com/YosysHQ/picorv32, unmodified. ISC licence, Copyright (C) 2015
Claire Xenia Wolf. The full notice is in the file header.

## llama2.c (`model/run.c`) and the stories260K model (`model/stories260K.bin`, `model/tok512.bin`)

`run.c` is from https://github.com/karpathy/llama2.c, unmodified. The weights and tokenizer are
from https://huggingface.co/karpathy/tinyllamas (`stories260K/`), unmodified, trained on the
TinyStories dataset. Both are published under the MIT licence:

```
MIT License

Copyright (c) 2023 Andrej

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`model/ref.py` and the forward pass in `fw/llm.c` are independent re-implementations of the
llama2.c inference algorithm (float32 numpy and fixed-point C respectively).

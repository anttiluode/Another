"""Hugging Face Space entry point for the Context lens.

Settings (Space -> Settings -> Variables):
  MODEL       default Qwen/Qwen3-1.7B   (Qwen/Qwen3-0.6B is about 3x faster on free CPU)
  MAX_CHARS   default 30000             longest passage one request may send
  MAX_NEW     default 600               longest retelling per chunk, in tokens
  MAX_CHUNKS  default 6                 longer texts are refused here (run locally for books)
"""
import os
import torch
import context

torch.set_num_threads(os.cpu_count() or 2)
reader = context.load(os.environ.get('MODEL', 'Qwen/Qwen3-1.7B'))
print('device:', reader.device)
context.serve(reader, int(os.environ.get('PORT', 7860)), open_browser=False, host='0.0.0.0',
              limits=dict(chars=int(os.environ.get('MAX_CHARS', 30000)), max_new=int(os.environ.get('MAX_NEW', 600)),
                          chunks=int(os.environ.get('MAX_CHUNKS', 6))))

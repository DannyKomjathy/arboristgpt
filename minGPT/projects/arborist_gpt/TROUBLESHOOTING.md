# Arborist GPT – Troubleshooting

## "DLL initialization routine failed" loading c10.dll (Windows)

This usually happens when PyTorch loads **after** other libraries (e.g. Streamlit’s stack). The app was updated so **PyTorch is imported before Streamlit**. If you still see the error:

1. **Restart the app**  
   Stop Streamlit (Ctrl+C) and run again:
   ```bash
   streamlit run projects/arborist_gpt/app.py
   ```

2. **Install Visual C++ Redistributable**  
   PyTorch on Windows often needs the Microsoft Visual C++ Redistributable 2015–2022 (x64):
   - https://aka.ms/vs/16/release/vc_redist.x64.exe  
   Install it, restart the PC if needed, then run the app again.

3. **Use CPU-only PyTorch**  
   If you installed a CUDA build and don’t need the GPU, reinstall the CPU build:
   ```bash
   pip uninstall torch -y
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
   Then run the app again.

4. **Run generation from the command line instead of the app**  
   If the app still fails only when clicking "Generate answer", you can use the script:
   ```bash
   python projects/arborist_gpt/generate.py "When should I prune fruit trees?"
   ```
   That runs in a separate process and often avoids the DLL issue.

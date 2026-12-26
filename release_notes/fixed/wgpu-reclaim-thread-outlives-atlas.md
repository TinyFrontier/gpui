gpui_renderer_wgpu: Stop the thread that frees dropped textures before the renderer is released, which could crash the graphics driver on quit.

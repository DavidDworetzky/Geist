"""Immutable upstream releases, byte counts and SHA-256 digests for opt-in downloads."""

PINS: dict[str, tuple[str, int, str]] = {
    "flux": (
        "https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/resolve/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965/split_files/diffusion_models/flux-2-klein-4b.safetensors",
        7751105712,
        "ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343",
    ),
    "flux_vae": (
        "https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/resolve/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965/split_files/vae/flux2-vae.safetensors",
        336211292,
        "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
    ),
    "qwen": (
        "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf",
        2497280256,
        "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
    ),
    "wan": (
        "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/d6258323e18f14c60d37899da97ca555f3118259/split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
        2838303560,
        "be531024cd9018cb5b48c40cfbb6a6191645b1c792eb8bf4f8c1c6e10f924dc5",
    ),
    "wan_vae": (
        "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/d6258323e18f14c60d37899da97ca555f3118259/split_files/vae/wan_2.1_vae.safetensors",
        253815318,
        "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b",
    ),
    "umt5": (
        "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7/umt5-xxl-encoder-Q8_0.gguf",
        6043068256,
        "2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc",
    ),
    "windows": (
        "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1266-da36a8e/sd-master-da36a8e-bin-win-cuda12-x64.zip",
        444001533,
        "d8798dad2d6badc28f52ee4b8179df44e8cd70cd5bdb2610cb2f0dc7dca46d44",
    ),
    "linux": (
        "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1266-da36a8e/sd-master-da36a8e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
        46130437,
        "b6e36b95c8806613eac304244002d67334df2096a066d770b9606b135a1ea216",
    ),
    "darwin": (
        "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1266-da36a8e/sd-master-da36a8e-bin-Darwin-macOS-26.7.3-arm64.zip",
        48737627,
        "eeeede13600ab0d67f2a09e5fceee4331f23d476ac16fe47bf307ad1a5855968",
    ),
    "cuda": (
        "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1266-da36a8e/cudart-sd-bin-win-cu12-x64.zip",
        563452046,
        "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d",
    ),
    "windows_ffmpeg": (
        "https://files.pythonhosted.org/packages/d9/07/73b19acba7237928a8199c5526d9370b842bf51db457c4cbe835d7d2b9cd/imageio_ffmpeg-0.8.2-py3-none-win_amd64.whl",
        38893844,
        "c5d528e1daa9c17c71d7a600c31e1a0983ca739a20dd014159b2b7431b0b1ea7",
    ),
    "linux_ffmpeg": (
        "https://files.pythonhosted.org/packages/5d/14/3b70aad546d18016d41ab45f41046ea0ab857a9b353fdf12f3f07a7a6f15/imageio_ffmpeg-0.8.2-py3-none-manylinux_2_28_x86_64.whl",
        67998765,
        "4749aa8d7c46c0c194373e97d0dba0b8cee66cd1c4fcea84a91ac37d46f79dc1",
    ),
    "darwin_ffmpeg": (
        "https://files.pythonhosted.org/packages/dc/4d/6dd3d55215c69761ffcdd5042ac761cc8b70f2777f363e0e7850336523d0/imageio_ffmpeg-0.8.2-py3-none-macosx_12_0_arm64.whl",
        22625837,
        "113f7c0b6ea4bbc67005ddb0d8b63ed27a35b01c13c79ea9c459442f627aa4f3",
    ),
}

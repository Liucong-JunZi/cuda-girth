"""NetworkX loads this metadata during import, before loading the CUDA extension."""


def get_info():
    return {
        "backend_name": "cuda_girth",
        "project": "cuda-girth",
        "package": "cuda_girth",
        "short_summary": "CUDA-accelerated girth for undirected simple graphs",
        "functions": {"girth": {}},
    }

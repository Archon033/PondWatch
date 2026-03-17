import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import uvicorn
from src.di_container import DIContainer
from src.controllers.api_controller import create_app

# 创建依赖注入容器
container = DIContainer()

# 创建 FastAPI 应用并注入依赖
app = create_app(container)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

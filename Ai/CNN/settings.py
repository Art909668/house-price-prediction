from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    image_path: str = r"C:\Users\Администратор\Documents\App\images.png"

settings = Settings()
import os
import sys
import platform
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any

def get_system_info() -> Dict[str, str]:
    """Get system information"""
    return {
        'platform': platform.system(),
        'platform_version': platform.version(),
        'architecture': platform.machine(),
        'python_version': sys.version,
        'cpu_count': str(os.cpu_count())
    }

def check_dependencies() -> Dict[str, bool]:
    """Check if required dependencies are available"""
    dependencies = {
        'pyaudio': False,
        'numpy': False,
        'librosa': False,
        'whisper': False,
        'transformers': False,
        'torch': False,
        'speech_recognition': False,
        'webrtcvad': False,
        'rich': False,
        'click': False
    }
    
    for dep in dependencies:
        try:
            __import__(dep)
            dependencies[dep] = True
        except ImportError:
            dependencies[dep] = False
    
    return dependencies

def install_package(package_name: str) -> bool:
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package_name])
        return True
    except subprocess.CalledProcessError:
        return False

def get_available_models() -> Dict[str, list]:
    """Get available models for different engines"""
    models = {
        'whisper': ['tiny', 'base', 'small', 'medium', 'large', 'large-v2', 'large-v3'],
        'transformers': [
            'openai/whisper-tiny',
            'openai/whisper-base',
            'openai/whisper-small',
            'openai/whisper-medium',
            'openai/whisper-large-v2',
            'openai/whisper-large-v3'
        ]
    }
    return models

def format_duration(seconds: float) -> str:
    """Format duration in seconds to human readable format"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"

def ensure_directory(path: str) -> Path:
    """Ensure directory exists, create if it doesn't"""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path

def get_file_size(file_path: str) -> str:
    """Get human readable file size"""
    size = os.path.getsize(file_path)
    
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    
    return f"{size:.1f} TB"

def validate_audio_file(file_path: str) -> bool:
    """Validate if file is a supported audio format"""
    supported_formats = {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.wma', '.aac'}
    file_ext = Path(file_path).suffix.lower()
    return file_ext in supported_formats

def get_temp_dir() -> Path:
    """Get temporary directory for the application"""
    import tempfile
    temp_dir = Path(tempfile.gettempdir()) / 'audio_transcriber'
    temp_dir.mkdir(exist_ok=True)
    return temp_dir

def cleanup_temp_files(temp_dir: Optional[str] = None) -> None:
    """Clean up temporary files"""
    import shutil
    
    if temp_dir is None:
        temp_dir = get_temp_dir()
    else:
        temp_dir = Path(temp_dir)
    
    if temp_dir.exists():
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass  # Ignore cleanup errors
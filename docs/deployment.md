# 🚀 Deployment Guide

## HuggingFace Spaces Deployment

### Quick Deploy
1. **Create Space**: Go to [HuggingFace Spaces](https://huggingface.co/spaces) → "Create new Space"
2. **Choose SDK**: Select "Gradio" 
3. **Upload Files**: Clone this repo and upload all files
4. **Set Secrets**: Add API keys in Space Settings → Repository secrets
5. **Launch**: Your app will be available at `https://huggingface.co/spaces/YOUR_USERNAME/SPACE_NAME`

### Environment Variables
```bash
GOOGLE_API_KEY=your_google_api_key_here
AZURE_SUBSCRIPTION_KEY=your_azure_key_here  
AZURE_REGION=eastus
```

### Hardware Recommendations
- **CPU Basic**: whisper-tiny, whisper-base models
- **CPU Upgrade**: whisper-small, whisper-medium models  
- **GPU**: whisper-large models, faster processing

## Local Development

### Setup
```bash
git clone your-repo
cd audio-transcription-tool
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
python app.py
```

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 7860
CMD ["python", "app.py"]
```

## Performance Optimization

### Model Selection
- **Development**: `openai/whisper-tiny` (39 MB)
- **Production**: `openai/whisper-base` (74 MB)  
- **High Quality**: `openai/whisper-small` (244 MB)
- **Best Accuracy**: `openai/whisper-medium` (769 MB)

### Memory Management
```python
# Optimize for CPU deployment
config = {
    "engines": {
        "transformers": {
            "model_name": "openai/whisper-base",
            "device": "cpu",
            "torch_dtype": "float32"
        }
    }
}
```
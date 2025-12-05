import torch
import numpy as np
import cv2
import torchvision.transforms as transforms

def get_last_conv_layer(model):
    """
    Get the last convolutional layer of DenseNet121
    """
    return model.features.denseblock4.denselayer16.conv2

def generate_gradcam(model, img_tensor, device):
    """
    Generate Grad-CAM visualization
    
    Args:
        model: Trained PyTorch model
        img_tensor: Preprocessed image tensor
        device: Device (cuda/cpu)
    
    Returns:
        numpy array: Grad-CAM overlay image
    """
    model.eval()
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    gradients = []
    activations = []
    
    def save_gradient(grad):
        gradients.append(grad)
    
    def save_activation(module, input, output):
        activations.append(output)
    
    # Register hooks
    conv_layer = get_last_conv_layer(model)
    forward_handle = conv_layer.register_forward_hook(save_activation)
    backward_handle = conv_layer.register_full_backward_hook(
        lambda m, gin, gout: save_gradient(gout[0])
    )
    
    try:
        # Forward pass
        output = model(img_tensor)
        class_idx = output.argmax(dim=1)[0]
        score = output[0, class_idx]
        
        # Backward pass
        model.zero_grad()
        score.backward()
        
        # Get activations and gradients
        act = activations[0].detach().squeeze(0)  # (C, H, W)
        grads = gradients[0].detach().squeeze(0)  # (C, H, W)
        
        # Compute weights
        weights = grads.mean(dim=(1, 2))  # (C,)
        
        # Compute Grad-CAM
        cam = torch.zeros(act.shape[1:], dtype=torch.float32, device=act.device)
        for i, w in enumerate(weights):
            cam += w * act[i, :, :]
        
        # Move to CPU and process
        cam = cam.cpu().numpy()
        cam = np.maximum(cam, 0)
        cam = cam - np.min(cam)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
        
        # Convert to uint8
        cam_uint8 = np.uint8(cam * 255)
        
        # Apply colormap
        heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
        
        # Get original image
        img_np = img_tensor.cpu().squeeze().permute(1, 2, 0).numpy()
        img_np = (img_np - np.min(img_np)) / (np.max(img_np) - np.min(img_np))
        
        # Resize heatmap to match image
        heatmap = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
        
        # Create overlay
        overlay = 0.4 * heatmap + 0.6 * img_np
        overlay = np.clip(overlay, 0, 1)
        overlay = (overlay * 255).astype(np.uint8)
        
        return overlay
    
    finally:
        # Remove hooks
        forward_handle.remove()
        backward_handle.remove()

def preprocess_image(image, target_size=(224, 224)):
    """
    Preprocess image for model input
    
    Args:
        image: PIL Image
        target_size: Target size tuple
    
    Returns:
        torch.Tensor: Preprocessed image tensor
    """

    
    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                           [0.229, 0.224, 0.225])
    ])
    
    return transform(image)
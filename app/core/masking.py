import torch
import torchvision.transforms as transforms
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import logging

from app.core.models.model import BiSeNet

# Configure logging
logger = logging.getLogger(__name__)

class MaskingEngine:
    def __init__(self, bisenet_path='models/bluesense_face_parse.pth', unet_path='models/bluesense_sakal_unet_v3.pth', only_face=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing MaskingEngine on device: {self.device}")
        
        self.only_face = only_face
        
        # 1. Load BiSeNet (Face Parser)
        logger.info(f"Loading BiSeNet from {bisenet_path}")
        self.face_net = BiSeNet(n_classes=19).to(self.device)
        self.face_net.load_state_dict(torch.load(bisenet_path, map_location=self.device, weights_only=True))
        self.face_net.eval()
        
        # 2. Load U-Net (Beard Masker) - only if we need it
        if not self.only_face:
            logger.info(f"Loading U-Net from {unet_path}")
            self.beard_net = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(self.device)
            self.beard_net.load_state_dict(torch.load(unet_path, map_location=self.device, weights_only=True))
            self.beard_net.eval()
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        logger.info("MaskingEngine models loaded into memory and ready.")

    def extract_face_mask(self, img_rgb):
        """Extracts skin mask using BiSeNet."""
        original_h, original_w = img_rgb.shape[:2]
        
        img_resized_bise = cv2.resize(img_rgb, (512, 512))
        tensor_bise = self.transform(img_resized_bise).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out_bise = self.face_net(tensor_bise)[0]
            parsing = out_bise.squeeze(0).cpu().numpy().argmax(0)
        
        skin_mask = np.zeros_like(parsing, dtype=np.uint8)
        # Class 1 and 10 are defined as skin by the user
        skin_mask[(parsing == 1) | (parsing == 10)] = 255
        bisenet_mask = cv2.resize(skin_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
        return bisenet_mask

    def generate_safe_mask(self, img_bgr):
        """
        Input: Original BGR Image
        Output: Numpy array mask where 100% pure skin is WHITE (255) and everything else is BLACK (0).
        """
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        original_h, original_w = img_rgb.shape[:2]
        
        # --- BiSeNet Mask ---
        bisenet_mask = self.extract_face_mask(img_rgb)
        
        if self.only_face:
            return bisenet_mask

        # Combine original photo with BiSeNet mask to paint background, hair, eyes black
        face_only_rgb = cv2.bitwise_and(img_rgb, img_rgb, mask=bisenet_mask)

        # --- U-Net Beard Mask ---
        # Feed the black-background clean face (face_only_rgb) to U-Net
        img_resized_unet = cv2.resize(face_only_rgb, (256, 256))
        tensor_unet = self.transform(img_resized_unet).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            out_unet = self.beard_net(tensor_unet)
            out_unet_probs = torch.sigmoid(out_unet).squeeze().cpu().numpy()
        
        beard_mask_256 = (out_unet_probs > 0.5).astype(np.uint8) * 255
        beard_mask_full = cv2.resize(beard_mask_256, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
        
        # --- Combine and make safe ---
        inverse_beard_mask = cv2.bitwise_not(beard_mask_full)
        final_safe_mask = cv2.bitwise_and(bisenet_mask, inverse_beard_mask)
        
        kernel_erode = np.ones((7, 7), np.uint8)
        eroded_mask = cv2.erode(final_safe_mask, kernel_erode, iterations=3)
        
        return eroded_mask

    def process_face_only(self, img_bgr):
        """Equivalent to olny_face.py - Returns image with only face extracted (beard model disabled)"""
        mask = self.generate_safe_mask(img_bgr)
        return cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

    def process_unet_cleaned(self, img_bgr):
        """Equivalent to mask_only_skin.py - Returns image with both face and beard masking applied"""
        mask = self.generate_safe_mask(img_bgr)
        return cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

    def process_head_only(self, img_bgr):
        """Returns the full head (eyes, lips, etc.) but removes background and hair."""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        original_h, original_w = img_rgb.shape[:2]
        
        img_resized_bise = cv2.resize(img_rgb, (512, 512))
        tensor_bise = self.transform(img_resized_bise).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out_bise = self.face_net(tensor_bise)[0]
            parsing = out_bise.squeeze(0).cpu().numpy().argmax(0)
        
        head_mask = np.zeros_like(parsing, dtype=np.uint8)
        
        # Keep everything EXCEPT: 0 (background), 14 (neck), 15 (necklace), 16 (clothing), 17 (hair), 18 (hat)
        valid_classes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        for c in valid_classes:
            head_mask[parsing == c] = 255
            
        bisenet_mask = cv2.resize(head_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
        
        return cv2.bitwise_and(img_bgr, img_bgr, mask=bisenet_mask)

"""
MTG Card Artwork Replacer
A comprehensive tool for replacing artwork in Magic: The Gathering cards
with interactive editing capabilities and automatic border correction.

Requirements:
- pip install opencv-python pillow numpy tkinter
"""

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


class MTGArtworkReplacer:
    """Main class for MTG card artwork replacement functionality."""

    def __init__(self):
        """Initialize the MTG Artwork Replacer."""
        self.card_image = None
        self.replacement_image = None
        self.artwork_box = None
        self.final_image = None
        mask_img = Image.open("fixed_mask_thresholded.png").convert("L")
        mask_array = np.array(mask_img)
        inverted_array = 255 - mask_array
        self.card_mask = Image.fromarray(inverted_array, mode="L")

        self.show_fullart = False

        # Interactive editing parameters
        self.offset_x = 0
        self.offset_y = 0
        self.scale_factor = 1.0
        self.min_scale = 0.1
        self.max_scale = 3.0

        # GUI components
        self.root = None
        self.canvas = None
        self.preview_image = None

    def load_card_image(self, file_path=None):
        """
        Load the MTG card image from file.

        Args:
            file_path (str, optional): Path to the card image file

        Returns:
            PIL.Image: Loaded card image or None if failed
        """
        try:
            if file_path is None:
                file_path = filedialog.askopenfilename(title="Select MTG Card Image", filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff")])

            if not file_path:
                return None

            # Load image using PIL
            self.card_image = Image.open(file_path).convert("RGB")
            print(f"Card image loaded: {self.card_image.size}")

            # Detect artwork box
            self.artwork_box = self._detect_artwork_box()
            if self.artwork_box is None:
                messagebox.showwarning("Warning", "Could not detect artwork box automatically.")
                return None

            return self.card_image

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load card image: {str(e)}")
            return None

    def load_replacement_image(self, file_path=None):
        """
        Load the replacement artwork image.

        Args:
            file_path (str, optional): Path to the replacement image file

        Returns:
            PIL.Image: Loaded replacement image or None if failed
        """
        try:
            if file_path is None:
                file_path = filedialog.askopenfilename(title="Select Replacement Artwork", filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff")])

            if not file_path:
                return None

            self.replacement_image = Image.open(file_path).convert("RGB")
            print(f"Replacement image loaded: {self.replacement_image.size}")

            # Reset transformation parameters
            self.offset_x = 0
            self.offset_y = 0
            self.scale_factor = 1.0

            return self.replacement_image

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load replacement image: {str(e)}")
            return None

    def _toggle_fullart(self):
        self.show_fullart = not self.show_fullart
        self.artwork_box = self._detect_artwork_box()
        self._update_preview()

    def _detect_artwork_box(self):
        """
        Detect the artwork box coordinates in the MTG card.
        Uses edge detection and contour analysis.

        Returns:
            tuple: (x, y, width, height) of artwork box or None if not found
        """
        if self.show_fullart:
            return (0, 0, *self.card_image.size)
        try:
            # Convert PIL to OpenCV format
            cv_image = cv2.cvtColor(np.array(self.card_image), cv2.COLOR_RGB2BGR)

            # Convert to grayscale
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            # Edge detection
            edges = cv2.Canny(blurred, 50, 150, apertureSize=3)

            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Filter contours by area and aspect ratio
            card_height, card_width = gray.shape
            min_area = (card_width * card_height) * 0.15  # At least 15% of card area
            max_area = (card_width * card_height) * 0.65  # At most 65% of card area

            potential_boxes = []

            for contour in contours:
                area = cv2.contourArea(contour)
                if min_area < area < max_area:
                    # Get bounding rectangle
                    x, y, w, h = cv2.boundingRect(contour)

                    # Check aspect ratio (MTG artwork is roughly rectangular)
                    aspect_ratio = w / h
                    if 0.7 < aspect_ratio < 1.8:  # Reasonable range for artwork
                        potential_boxes.append((x, y, w, h, area))

            if not potential_boxes:
                # Fallback: estimate based on typical MTG card proportions
                return self._estimate_artwork_box()

            # Select the largest valid contour
            potential_boxes.sort(key=lambda x: x[4], reverse=True)
            x, y, w, h, _ = potential_boxes[0]

            print(f"Detected artwork box: ({x}, {y}, {w}, {h})")
            return (x, y, w, h)

        except Exception as e:
            print(f"Error detecting artwork box: {str(e)}")
            return self._estimate_artwork_box()

    def _estimate_artwork_box(self):
        """
        Estimate artwork box based on typical MTG card proportions.

        Returns:
            tuple: (x, y, width, height) of estimated artwork box
        """
        if self.card_image is None:
            return None

        width, height = self.card_image.size

        # Typical MTG card artwork proportions (approximate)
        art_x = 57  # 8% from left
        art_y = 117  # 14% from top
        art_w = 686 - art_x  # 84% of card width
        art_h = 578 - art_y  # 42% of card height (artwork area)

        print(f"Estimated artwork box: ({art_x}, {art_y}, {art_w}, {art_h})")
        return (art_x, art_y, art_w, art_h)

    def align_and_scale_image(self, replacement_image=None, scale=None, offset_x=None, offset_y=None):
        """
        Align and scale the replacement image to fit the artwork box.

        Args:
            replacement_image (PIL.Image, optional): Image to process
            scale (float, optional): Scale factor
            offset_x (int, optional): X offset
            offset_y (int, optional): Y offset

        Returns:
            PIL.Image: Processed replacement image
        """
        if replacement_image is None:
            replacement_image = self.replacement_image
        if replacement_image is None or self.artwork_box is None:
            return None

        # Use provided parameters or current settings
        if scale is not None:
            self.scale_factor = max(self.min_scale, min(self.max_scale, scale))
        if offset_x is not None:
            self.offset_x = offset_x
        if offset_y is not None:
            self.offset_y = offset_y

        box_x, box_y, box_w, box_h = self.artwork_box

        # Calculate scaled dimensions while preserving aspect ratio
        orig_w, orig_h = replacement_image.size
        aspect_ratio = orig_w / orig_h

        # Scale to fit the artwork box
        if aspect_ratio > (box_w / box_h):
            # Image is wider, fit to height
            new_h = int(box_h * self.scale_factor)
            new_w = int(new_h * aspect_ratio)
        else:
            # Image is taller, fit to width
            new_w = int(box_w * self.scale_factor)
            new_h = int(new_w / aspect_ratio)

        # Resize the image
        scaled_image = replacement_image.resize((new_w, new_h), Image.LANCZOS)

        # Create a new image with the artwork box dimensions
        box_image = Image.new("RGB", (box_w, box_h), (0, 0, 0))

        # Calculate position to paste the scaled image
        paste_x = (box_w - new_w) // 2 + self.offset_x
        paste_y = (box_h - new_h) // 2 + self.offset_y

        # Ensure the image stays within bounds (crop if necessary)
        if paste_x < 0:
            crop_left = -paste_x
            scaled_image = scaled_image.crop((crop_left, 0, new_w, new_h))
            new_w -= crop_left
            paste_x = 0

        if paste_y < 0:
            crop_top = -paste_y
            scaled_image = scaled_image.crop((0, crop_top, new_w, new_h))
            new_h -= crop_top
            paste_y = 0

        if paste_x + new_w > box_w:
            crop_right = paste_x + new_w - box_w
            scaled_image = scaled_image.crop((0, 0, new_w - crop_right, new_h))
            new_w -= crop_right

        if paste_y + new_h > box_h:
            crop_bottom = paste_y + new_h - box_h
            scaled_image = scaled_image.crop((0, 0, new_w, new_h - crop_bottom))
            new_h -= crop_bottom

        # Paste the scaled image
        if new_w > 0 and new_h > 0:
            box_image.paste(scaled_image, (paste_x, paste_y))

        return box_image

    def apply_one_border_effect(self, artwork_image, border_offset, light_factor):
        """
        Apply MTG-style border effect to the artwork.
        Creates subtle darker outer edge and lighter inner edge.

        Args:
            artwork_image (PIL.Image): Artwork image to add border to
            border_offset (int): which index of inner border should have this effect
            light_factor (float): lighten or darken the pixels of the border

        Returns:
            PIL.Image: Image with border effect applied
        """
        # Figure out width and height
        width, height = artwork_image.size

        # Convert to numpy array for easier pixel manipulation
        img_array = np.array(artwork_image)

        # Create masks for border areas
        border_mask = np.zeros((height, width), dtype=bool)

        # Create border mask (thickness of 1)
        start_border = border_offset
        end_border = start_border + 1
        img_height, img_width, _ = img_array.shape

        border_mask[start_border:end_border, :] = True  # Top
        border_mask[img_height - end_border : img_height - start_border, :] = True  # Bottom
        border_mask[:, start_border:end_border] = True  # Left
        border_mask[:, img_width - end_border : img_width - start_border] = True  # Right

        # Apply light effect to border
        img_array[border_mask] = np.clip(img_array[border_mask] * light_factor, 0, 255).astype(np.uint8)

        # Convert back to PIL Image
        bordered_image = Image.fromarray(img_array)

        return bordered_image

    def apply_border_effect(self, artwork_image):
        """
        Apply MTG-style border effect to the artwork.
        Creates subtle darker outer edge and lighter inner edge.

        Args:
            artwork_image (PIL.Image): Artwork image to add border to

        Returns:
            PIL.Image: Image with border effect applied
        """
        if artwork_image is None:
            return None

        bordered_image = self.apply_one_border_effect(artwork_image, 0, 0.05)
        bordered_image = self.apply_one_border_effect(bordered_image, 1, 0.5)
        bordered_image = self.apply_one_border_effect(bordered_image, 2, 1.2)
        return bordered_image

    def create_final_image(self):
        """
        Create the final MTG card with replaced artwork.

        Returns:
            PIL.Image: Final card image or None if failed
        """
        if self.card_image is None or self.replacement_image is None or self.artwork_box is None:
            return None

        # Create a copy of the original card
        final_card = self.card_image.copy()

        # Process the replacement artwork
        processed_artwork = self.align_and_scale_image()
        if processed_artwork is None:
            return None

        # Apply border effect
        # bordered_artwork = self.apply_border_effect(processed_artwork)
        bordered_artwork = processed_artwork

        # Paste the processed artwork onto the card
        box_x, box_y, box_w, box_h = self.artwork_box
        final_card.paste(bordered_artwork, (box_x, box_y))
        if self.show_fullart:
            final_card.paste(self.card_image, (box_x, box_y), mask=self.card_mask)

        self.final_image = final_card
        return final_card

    def save_final_image(self, file_path=None):
        """
        Save the final edited MTG card image.

        Args:
            file_path (str, optional): Output file path

        Returns:
            bool: True if saved successfully, False otherwise
        """
        if self.final_image is None:
            self.create_final_image()

        if self.final_image is None:
            messagebox.showerror("Error", "No final image to save")
            return False

        try:
            if file_path is None:
                file_path = filedialog.asksaveasfilename(title="Save Final MTG Card", defaultextension=".png", filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")])

            if not file_path:
                return False

            self.final_image.save(file_path, quality=95)
            messagebox.showinfo("Success", f"Image saved to: {file_path}")
            return True

        except Exception as e:
            messagebox.showerror("Error", f"Failed to save image: {str(e)}")
            return False

    def create_gui(self):
        """Create and display the interactive GUI."""
        self.root = tk.Tk()
        self.root.title("MTG Card Artwork Replacer")
        self.root.geometry("1000x700")

        # Create main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Control frame
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))

        # File loading buttons
        ttk.Button(control_frame, text="Load Card Image", command=self._load_card_gui).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="Load Replacement Art", command=self._load_replacement_gui).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Checkbutton(control_frame, text="Fullart", command=self._toggle_fullart).pack(side=tk.LEFT, padx=(0, 5))

        # Transform controls frame
        transform_frame = ttk.LabelFrame(control_frame, text="Transform Controls")
        transform_frame.pack(side=tk.LEFT, padx=(20, 0))

        # Scale control
        ttk.Label(transform_frame, text="Scale:").grid(row=0, column=0, sticky=tk.W)
        self.scale_var = tk.DoubleVar(value=1.0)
        scale_scale = ttk.Spinbox(transform_frame, from_=self.min_scale, to=self.max_scale, textvariable=self.scale_var, command=self._on_transform_change, increment=0.1)
        scale_scale.grid(row=0, column=1, padx=(5, 0))

        # Position controls
        ttk.Label(transform_frame, text="X Offset:").grid(row=1, column=0, sticky=tk.W)
        self.offset_x_var = tk.IntVar(value=0)
        offset_x_scale = ttk.Spinbox(transform_frame, from_=-200, to=200, textvariable=self.offset_x_var, command=self._on_transform_change)
        offset_x_scale.grid(row=1, column=1, padx=(5, 0))

        ttk.Label(transform_frame, text="Y Offset:").grid(row=2, column=0, sticky=tk.W)
        self.offset_y_var = tk.IntVar(value=0)
        offset_y_scale = ttk.Spinbox(transform_frame, from_=-200, to=200, textvariable=self.offset_y_var, command=self._on_transform_change)
        offset_y_scale.grid(row=2, column=1, padx=(5, 0))

        # Action buttons
        action_frame = ttk.Frame(control_frame)
        action_frame.pack(side=tk.RIGHT)

        ttk.Button(action_frame, text="Save Final Image", command=self.save_final_image).pack(side=tk.LEFT)

        # Canvas for image preview
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(canvas_frame, bg="white")
        h_scroll = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        v_scroll = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=h_scroll.set, yscrollcommand=v_scroll.set)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        # Status bar
        self.status_var = tk.StringVar(value="Ready - Load card image and replacement artwork to begin")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(fill=tk.X, pady=(5, 0))

        self.root.mainloop()

    def _load_card_gui(self):
        """GUI wrapper for loading card image."""
        if self.load_card_image():
            self.status_var.set("Card image loaded successfully")
            self._update_preview()

    def _load_replacement_gui(self):
        """GUI wrapper for loading replacement image."""
        if self.load_replacement_image():
            self.status_var.set("Replacement artwork loaded successfully")
            self._reset_transform_controls()
            self._update_preview()

    def _reset_transform_controls(self):
        """Reset transform control variables."""
        self.scale_var.set(1.0)
        self.offset_x_var.set(0)
        self.offset_y_var.set(0)

    def _on_transform_change(self, event=None):
        """Handle transform control changes."""
        self.scale_factor = self.scale_var.get()
        self.offset_x = self.offset_x_var.get()
        self.offset_y = self.offset_y_var.get()
        self._update_preview()

    def _update_preview(self):
        """Update the canvas preview."""
        if self.card_image is None:
            return

        # Create preview image
        if self.replacement_image is not None and self.artwork_box is not None:
            preview_image = self.create_final_image()
        else:
            preview_image = self.card_image

        if preview_image is None:
            return

        # Resize for display if too large
        display_image = preview_image.copy()
        max_display_size = (800, 600)
        display_image.thumbnail(max_display_size, Image.LANCZOS)

        # Convert to PhotoImage for tkinter
        self.preview_photo = ImageTk.PhotoImage(display_image)

        # Update canvas
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.preview_photo)
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))


def main():
    """Main function to run the MTG Artwork Replacer."""
    print("MTG Card Artwork Replacer")
    print("=" * 30)

    # Create the replacer instance
    replacer = MTGArtworkReplacer()

    # Launch GUI
    try:
        replacer.create_gui()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user")
    except Exception as e:
        print(f"Error: {str(e)}")


if __name__ == "__main__":
    main()

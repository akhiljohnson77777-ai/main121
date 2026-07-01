from huggingface_hub import InferenceClient
from PIL import Image
from config import HF_API_KEY

MODELS = [
    "stabilityai/stable-diffusion-2-inpainting",
    "runwayml/stable-diffusion-inpainting"
]

client = InferenceClient(api_key=HF_API_KEY)

def generate_inpainting_image(prompt, image_path, mask_path):
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("RGB")

    for model in MODELS:
        try:
            result = client.image_to_image(
                image=image,
                mask_image=mask,
                prompt=prompt,
                model=model
            )
            print(f"Used model: {model}")
            return result
        except Exception:
            print(f"{model} failed, trying next...")
    raise Exception("All models failed.")

def main():
    prompt = input("Enter restoration description: ").strip()

    if not prompt:
        print("Description cannot be empty.")
        return

    restored = generate_inpainting_image(
        prompt,
        "example.jpg",
        "old_photo_mask.png"
    )

    restored.show()

    choice = input("Do you want to save the restored image? (yes/no): ").strip().lower()

    if choice == "yes":
        restored.save("old_photo_restored.png")
        print("Image saved as old_photo_restored.png")

if __name__ == "__main__":
    main()
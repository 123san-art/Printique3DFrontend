document.addEventListener('DOMContentLoaded', () => {
    const generateBtn = document.getElementById('generate-btn');
    const status = document.getElementById('generation-status');
    const modelViewer = document.getElementById('model-viewer');

    generateBtn.addEventListener('click', async () => {
        const textPrompt = document.getElementById('text-prompt').value.trim();
        const imageInput = document.getElementById('image')?.files[0];
        const formData = new FormData();
        if (textPrompt) formData.append("text_prompt", textPrompt);
        if (imageInput) formData.append("image", imageInput);

        status.textContent = "⏳ Generating 3D model, please wait...";

        try {
            const response = await fetch("/generate", {
                method: "POST",
                body: formData
            });

            const data = await response.json();
            if (data.model_url) {
                modelViewer.src = data.model_url;
                status.textContent = "✅ Model generated successfully!";
            } else {
                status.textContent = "❌ Failed to generate model.";
            }
        } catch (err) {
            console.error(err);
            status.textContent = "❌ Error connecting to backend.";
        }
    });
});

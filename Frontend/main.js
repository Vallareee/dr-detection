document.getElementById("uploadBtn").onclick = async () => {
  const fileInput = document.getElementById("fileInput");
  const result = document.getElementById("result");

  if (!fileInput.files.length) {
    result.innerText = "Please choose an image first.";
    return;
  }

  const file = fileInput.files[0];
  const formData = new FormData();
  formData.append("image", file);

  try {
    const res = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      body: formData
    });

    const data = await res.json();
    result.innerText = `Prediction: ${data.class_label} (confidence: ${data.confidence.toFixed(2)})`;
  } catch (err) {
    result.innerText = "Error: " + err;
  }
};
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");

fileInput.onchange = () => {
  const file = fileInput.files[0];
  if (file) {
    preview.src = URL.createObjectURL(file);
    preview.style.display = "block";
  }
};

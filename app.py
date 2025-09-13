from flask import Flask, render_template, request
from transformers import PegasusForConditionalGeneration, PegasusTokenizer
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

# Load model and tokenizer
model_name = 'tuner007/pegasus_paraphrase'  # Use the model you want to load
model = PegasusForConditionalGeneration.from_pretrained(model_name)
tokenizer = PegasusTokenizer.from_pretrained(model_name)

def get_response(input_text, num_return_sequences=5, num_beams=5):
    """Generate paraphrased versions of the input text."""
    batch = tokenizer([input_text], truncation=True, padding='longest', max_length=60, return_tensors="pt")
    translated = model.generate(
        **batch,
        max_length=60,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        temperature=1.5  # Add temperature for more variation
    )
    paraphrases = tokenizer.batch_decode(translated, skip_special_tokens=True)
    return paraphrases

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/paraphrase', methods=['POST'])
def generate():
    try:
        input_text = request.form['text']
        num_paraphrases = int(request.form['num_paraphrases'])

        if not input_text.strip():
            return render_template('index.html', error="Please enter some text to paraphrase.")
        
        logging.info(f"Generating {num_paraphrases} paraphrases for the input text: {input_text}")
        
        paraphrases = get_response(input_text, num_return_sequences=num_paraphrases, num_beams=5)

        return render_template('index.html', input_text=input_text, paraphrases=paraphrases)
    
    except Exception as e:
        logging.error(f"Error generating paraphrases: {e}")
        return render_template('index.html', error="An error occurred while generating paraphrases.")

if __name__ == '__main__':
    app.run(debug=True)

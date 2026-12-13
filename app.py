import gradio as gr
import traceback

from alphabet_recognizer import recognize_alphabet
from text_recognizer import recognize_text
from sentence_recognizer import recognize_sentence
from text_corrector import correct_text


# Recognition Engine
def predict(image, mode):

    try:

        print("\n--- Recognition Started ---", flush=True)
        print("Selected Mode:", mode, flush=True)

        if image is None:
            return "", "", "Please write something."

        if isinstance(image, dict):

            composite = image.get("composite")

            if composite is None:
                return "", "", "Please write something."

            if hasattr(composite, "shape"):
                print("Image Shape:", composite.shape, flush=True)

        # Alphabet Recognition
        if mode == "Alphabet":

            letter, confidence = recognize_alphabet(image)

            if confidence == 0:
                return "", "", letter

            return (
                letter,
                letter,
                f"Confidence: {confidence:.2f}%"
            )

        # Word Recognition
        elif mode == "Word":

            text = recognize_text(image)

            if not text:
                return "", "", "No handwriting detected."

            print("Recognized Word:", text, flush=True)

            return (
                text,
                text,
                "Word Recognition Completed"
            )

        # Sentence Recognition
        elif mode == "Sentence":

            text = recognize_sentence(image)

            if not text:
                return "", "", "No handwriting detected."

            formatted = correct_text(text)

            print("Raw Text:", text, flush=True)
            print("Formatted Text:", formatted, flush=True)

            return (
                text,
                formatted,
                "Sentence Recognition Completed"
            )

        return "", "", "Select a recognition mode."

    except Exception as error:

        traceback.print_exc()

        return (
            "",
            "",
            f"{type(error).__name__}: {error}"
        )


# Clear Dashboard
def clear_all():

    return None, "", "", "Ready"


# InkVision Dashboard
with gr.Blocks(title="InkVision") as demo:

    gr.Markdown(
        """
        # InkVision
        ### Intelligent Handwriting-to-Text Recognition

        Convert normal and cursive handwriting into digital text.
        """
    )

    mode = gr.Radio(
        choices=["Alphabet", "Word", "Sentence"],
        value="Alphabet",
        label="Recognition Mode"
    )

    with gr.Row():

        # Handwriting Input
        with gr.Column(scale=3):

            canvas = gr.Sketchpad(
                label="Handwriting Canvas",
                type="numpy",
                image_mode="RGB",
                canvas_size=(900, 400),
                brush=gr.Brush(
                    colors=["#000000"],
                    default_size=4
                )
            )

            gr.Markdown(
                """
                Write naturally using normal or cursive handwriting.
                Leave sufficient space between separate text lines.
                """
            )

            with gr.Row():

                recognize_button = gr.Button(
                    "Recognize Text",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "Clear Canvas"
                )

        # Recognition Output
        with gr.Column(scale=2):

            raw_output = gr.Textbox(
                label="Recognized Text",
                lines=4,
                placeholder="Original recognized text..."
            )

            formatted_output = gr.Textbox(
                label="Formatted Text",
                lines=4,
                placeholder="Formatted text..."
            )

            status = gr.Textbox(
                label="Recognition Status",
                value="Ready",
                lines=2,
                interactive=False
            )

    # Recognition Event
    recognize_button.click(
        fn=predict,
        inputs=[canvas, mode],
        outputs=[
            raw_output,
            formatted_output,
            status
        ]
    )

    # Clear Event
    clear_button.click(
        fn=clear_all,
        outputs=[
            canvas,
            raw_output,
            formatted_output,
            status
        ]
    )

    gr.Markdown(
        """
        ---
        **InkVision | CNN · Transformer OCR · NLP**
        """
    )


# Launch Application
if __name__ == "__main__":

    demo.launch(
        share=False,
        inbrowser=True,
        show_error=True
    )
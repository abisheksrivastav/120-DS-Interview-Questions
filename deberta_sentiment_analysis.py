# Import the pipeline class from the transformers library
from transformers import pipeline

def deberta_sentiment_analysis():
    """
    This function demonstrates how to use a pre-trained DeBERTa model
    for sentiment analysis using the Hugging Face transformers library.
    """
    # Create a sentiment analysis pipeline.
    # This will download and cache a pre-trained model and tokenizer.
    # We are using "mrm8488/deberta-v3-ft-financial-news-sentiment-analysis", a DeBERTa model
    # fine-tuned for sentiment analysis.
    print("Loading sentiment analysis model...")
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="mrm8488/deberta-v3-ft-financial-news-sentiment-analysis"
    )
    print("Model loaded successfully.")

    # Example texts for sentiment analysis
    texts = [
        "This is an amazing library! I love how easy it is to use.",
        "The documentation is a bit confusing, I had a hard time getting started.",
        "This is a neutral statement.",
        "I can't believe how bad this product is. I'm very disappointed."
    ]

    # Get sentiment predictions
    results = sentiment_pipeline(texts)

    # Print the results
    print("\nSentiment Analysis Results:")
    for text, result in zip(texts, results):
        print(f"Text: \"{text}\"")
        print(f"  Label: {result['label']}, Score: {result['score']:.4f}")
        print("-" * 20)

if __name__ == "__main__":
    deberta_sentiment_analysis()

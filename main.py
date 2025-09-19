# AI Product Review Sentiment Analysis Backend
# Built with FastAPI for easy frontend integration

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from typing import List, Dict, Any, Optional
import uvicorn
import re
import statistics
from textblob import TextBlob
import nltk
from datetime import datetime
import logging

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/brown')
except LookupError:
    nltk.download('brown')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Product Review Sentiment Analysis API",
    description="Analyze e-commerce product reviews for sentiment with confidence scores",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response validation
class SingleReviewRequest(BaseModel):
    review_text: str
    product_name: Optional[str] = "Unknown Product"
    
    @validator('review_text')
    def validate_review_text(cls, v):
        if not v or len(v.strip()) < 3:
            raise ValueError('Review text must be at least 3 characters long')
        if len(v) > 5000:
            raise ValueError('Review text cannot exceed 5000 characters')
        return v.strip()

class BulkReviewRequest(BaseModel):
    reviews: List[str]
    product_name: Optional[str] = "Unknown Product"
    
    @validator('reviews')
    def validate_reviews(cls, v):
        if not v:
            raise ValueError('Reviews list cannot be empty')
        if len(v) > 100:
            raise ValueError('Cannot process more than 100 reviews at once')
        
        # Validate each review
        for i, review in enumerate(v):
            if not review or len(review.strip()) < 3:
                raise ValueError(f'Review at index {i} must be at least 3 characters long')
            if len(review) > 5000:
                raise ValueError(f'Review at index {i} cannot exceed 5000 characters')
        
        return [review.strip() for review in v]

class SentimentResult(BaseModel):
    sentiment: str  # 'positive', 'negative', 'neutral'
    confidence: float  # 0-100 percentage
    polarity_score: float  # -1 to 1 raw score
    label: str  # User-friendly label
    processed_text: str

class BulkSentimentResult(BaseModel):
    total_reviews: int
    results: List[SentimentResult]
    summary: Dict[str, Any]
    processing_time: float

# Sentiment Analysis Engine
class SentimentAnalyzer:
    def __init__(self):
        self.positive_threshold = 0.1
        self.negative_threshold = -0.1
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess review text"""
        # Remove extra whitespace and newlines
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation for sentiment
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        
        # Convert to lowercase for processing
        return text.lower().strip()
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of a single review"""
        try:
            # Clean the text
            cleaned_text = self.clean_text(text)
            
            # Use TextBlob for sentiment analysis
            blob = TextBlob(cleaned_text)
            polarity = blob.sentiment.polarity  # -1 to 1
            
            # Determine sentiment category
            if polarity > self.positive_threshold:
                sentiment = "positive"
                label = "Positive"
            elif polarity < self.negative_threshold:
                sentiment = "negative"  
                label = "Negative"
            else:
                sentiment = "neutral"
                label = "Neutral"
            
            # Calculate confidence percentage (0-100)
            # Convert polarity (-1 to 1) to confidence (0-100)
            confidence = abs(polarity) * 100
            confidence = min(max(confidence, 0), 100)  # Ensure 0-100 range
            
            # For neutral sentiments, confidence is lower
            if sentiment == "neutral":
                confidence = max(50 - (abs(polarity) * 50), 10)
            
            return {
                "sentiment": sentiment,
                "confidence": round(confidence, 2),
                "polarity_score": round(polarity, 4),
                "label": label,
                "processed_text": cleaned_text[:200] + "..." if len(cleaned_text) > 200 else cleaned_text
            }
            
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Sentiment analysis failed: {str(e)}")
    
    def analyze_bulk_sentiment(self, reviews: List[str]) -> Dict[str, Any]:
        """Analyze sentiment for multiple reviews"""
        start_time = datetime.now()
        
        try:
            results = []
            sentiments = {"positive": 0, "negative": 0, "neutral": 0}
            confidences = []
            polarity_scores = []
            
            for review in reviews:
                result = self.analyze_sentiment(review)
                results.append(result)
                
                # Collect statistics
                sentiments[result["sentiment"]] += 1
                confidences.append(result["confidence"])
                polarity_scores.append(result["polarity_score"])
            
            # Calculate summary statistics
            total_reviews = len(reviews)
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Calculate percentages
            sentiment_percentages = {
                "positive_percentage": round((sentiments["positive"] / total_reviews) * 100, 2),
                "negative_percentage": round((sentiments["negative"] / total_reviews) * 100, 2),
                "neutral_percentage": round((sentiments["neutral"] / total_reviews) * 100, 2)
            }
            
            # Overall satisfaction score (weighted average)
            positive_weight = sentiments["positive"] * 1.0
            neutral_weight = sentiments["neutral"] * 0.5  
            negative_weight = sentiments["negative"] * 0.0
            
            overall_satisfaction = round(
                ((positive_weight + neutral_weight + negative_weight) / total_reviews) * 100, 2
            )
            
            summary = {
                "sentiment_breakdown": sentiments,
                **sentiment_percentages,
                "overall_satisfaction": overall_satisfaction,
                "average_confidence": round(statistics.mean(confidences), 2),
                "average_polarity": round(statistics.mean(polarity_scores), 4),
                "most_common_sentiment": max(sentiments, key=sentiments.get)
            }
            
            return {
                "total_reviews": total_reviews,
                "results": results,
                "summary": summary,
                "processing_time": round(processing_time, 3)
            }
            
        except Exception as e:
            logger.error(f"Error in bulk sentiment analysis: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Bulk analysis failed: {str(e)}")

# Initialize sentiment analyzer
analyzer = SentimentAnalyzer()

# API Routes
@app.get("/")
async def root():
    """Health check and API info"""
    return {
        "message": "AI Product Review Sentiment Analysis API",
        "version": "1.0.0",
        "status": "healthy",
        "endpoints": {
            "single_analysis": "/api/analyze-single",
            "bulk_analysis": "/api/analyze-bulk",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "sentiment-analysis-api",
        "version": "1.0.0"
    }

@app.post("/api/analyze-single", response_model=SentimentResult)
async def analyze_single_review(request: SingleReviewRequest):
    """
    Analyze sentiment of a single product review
    
    Returns sentiment (positive/negative/neutral) with confidence percentage
    """
    try:
        logger.info(f"Analyzing single review for product: {request.product_name}")
        
        result = analyzer.analyze_sentiment(request.review_text)
        
        logger.info(f"Analysis complete: {result['sentiment']} ({result['confidence']}%)")
        
        return SentimentResult(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in single analysis: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/api/analyze-bulk", response_model=BulkSentimentResult)
async def analyze_bulk_reviews(request: BulkReviewRequest):
    """
    Analyze sentiment of multiple product reviews
    
    Returns individual results plus summary statistics and satisfaction percentage
    """
    try:
        logger.info(f"Analyzing {len(request.reviews)} reviews for product: {request.product_name}")
        
        result = analyzer.analyze_bulk_sentiment(request.reviews)
        
        logger.info(f"Bulk analysis complete: {result['processing_time']}s")
        logger.info(f"Overall satisfaction: {result['summary']['overall_satisfaction']}%")
        
        return BulkSentimentResult(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in bulk analysis: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

# Additional utility endpoint for frontend
@app.get("/api/test-connection")
async def test_connection():
    """Test endpoint for frontend connectivity"""
    return {
        "connected": True,
        "message": "Backend is ready for frontend integration!",
        "timestamp": datetime.now().isoformat()
    }

# Run the server
if __name__ == "__main__":
    print("🚀 Starting AI Product Review Sentiment Analysis Backend...")
    print("📊 Ready for frontend integration!")
    print("🌐 API will be available at: http://localhost:8000")
    print("📚 API Documentation: http://localhost:8000/docs")
    
    uvicorn.run(
        "main:app",  # Assuming this file is saved as main.py
        host="0.0.0.0",
        port=8000,
        reload=True,  # Enable auto-reload for development
        log_level="info"
    )
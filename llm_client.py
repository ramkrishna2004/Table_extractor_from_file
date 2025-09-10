import httpx
import asyncio
import json
from typing import Dict, List, Optional, Any
from pathlib import Path
import base64
import logging

from config import LLM_ENDPOINT, LLM_MODEL, LLM_TIMEOUT, LLM_TEMPERATURE, LLM_MAX_TOKENS, logger

class OllamaClient:
    """Async client for Ollama LLM API with timeout and retry logic."""
    
    def __init__(self):
        self.endpoint = LLM_ENDPOINT
        self.model = LLM_MODEL
        self.timeout = LLM_TIMEOUT
        self.temperature = LLM_TEMPERATURE
        self.max_tokens = LLM_MAX_TOKENS
        self.client = httpx.AsyncClient(timeout=self.timeout)
    
    async def health_check(self) -> bool:
        """Check if Ollama server is available and model is loaded."""
        try:
            # 1) Try OpenAI-compatible models endpoint first
            try:
                resp_models = await self.client.get(f"{self.endpoint}/v1/models")
                if resp_models.status_code == 200:
                    data = resp_models.json() or {}
                    models = data.get("data", [])
                    model_ids = [m.get("id", "") for m in models]
                    if self.model in model_ids or len(model_ids) > 0:
                        logger.info("LLM health: /v1/models reachable; proceeding")
                        return True if (self.model in model_ids or len(model_ids) > 0) else False
            except Exception:
                # Fall through to next probe
                pass

            # 2) Fallback to Ollama-specific tags endpoint
            try:
                resp_tags = await self.client.get(f"{self.endpoint}/api/tags")
                if resp_tags.status_code == 200:
                    models = resp_tags.json().get("models", [])
                    model_names = [model.get("name", "") for model in models]
                    if self.model in model_names or len(model_names) > 0:
                        logger.info("LLM health: /api/tags reachable; proceeding")
                        return True
            except Exception:
                # Fall through to next probe
                pass

            # 3) Last-resort: tiny chat completion probe
            probe_messages = [
                {"role": "system", "content": "You are a health probe."},
                {"role": "user", "content": "pong"}
            ]
            resp_probe = await self.client.post(
                f"{self.endpoint}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": probe_messages,
                    "temperature": 0,
                    "max_tokens": 1,
                    "stream": False
                },
                headers={"Content-Type": "application/json"}
            )
            if resp_probe.status_code == 200:
                logger.info("LLM health: chat probe succeeded")
                return True

            logger.warning(
                f"LLM health failed: models/tags probe and chat probe unsuccessful (status {resp_probe.status_code})"
            )
            return False
            
        except Exception as exc:
            logger.error(f"Ollama health check failed: {exc}")
            return False
    
    async def chat_completion(
        self, 
        messages: List[Dict[str, str]], 
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Send chat completion request to Ollama."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature or self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": stream
        }
        
        try:
            response = await self.client.post(
                f"{self.endpoint}/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                result = response.json()
                logger.info(f"LLM request successful. Tokens used: {result.get('usage', {}).get('total_tokens', 'unknown')}")
                return result
            else:
                logger.error(f"LLM request failed: {response.status_code} - {response.text}")
                return None
                
        except httpx.TimeoutException:
            logger.error(f"LLM request timed out after {self.timeout} seconds")
            return None
        except Exception as exc:
            logger.error(f"LLM request failed with exception: {exc}")
            return None
    
    async def extract_tables_from_text(
        self, 
        text_content: str, 
        page_number: int = 1,
        document_type: str = "PDF"
    ) -> Optional[Dict[str, Any]]:
        """Extract tables from text content using LLM."""
        from prompts import get_table_extraction_prompt
        
        messages = [
            {
                "role": "system", 
                "content": get_table_extraction_prompt(document_type, page_number)
            },
            {
                "role": "user", 
                "content": f"Extract all tables from this {document_type} page {page_number} content:\n\n{text_content}"
            }
        ]
        
        result = await self.chat_completion(messages, temperature=0.1)  # Low temperature for consistent extraction
        return result
    
    async def extract_tables_from_image(
        self, 
        image_path: str, 
        page_number: int = 1,
        document_type: str = "PDF"
    ) -> Optional[Dict[str, Any]]:
        """Extract tables from image using LLM with base64 encoded image."""
        try:
            # Read and encode image
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
            
            from prompts import get_image_table_extraction_prompt
            
            messages = [
                {
                    "role": "system", 
                    "content": get_image_table_extraction_prompt(document_type, page_number)
                },
                {
                    "role": "user", 
                    "content": [
                        {
                            "type": "text",
                            "text": f"Extract all tables from this {document_type} page {page_number} image:"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_data}"
                            }
                        }
                    ]
                }
            ]
            
            result = await self.chat_completion(messages, temperature=0.1)
            return result
            
        except Exception as exc:
            logger.error(f"Failed to extract tables from image {image_path}: {exc}")
            return None
    
    async def validate_and_enhance_tables(
        self, 
        extracted_tables: List[Dict], 
        original_text: str,
        page_number: int = 1
    ) -> Optional[Dict[str, Any]]:
        """Validate and enhance extracted tables using LLM."""
        from prompts import get_table_validation_prompt
        
        tables_json = json.dumps(extracted_tables, indent=2)
        
        messages = [
            {
                "role": "system", 
                "content": get_table_validation_prompt()
            },
            {
                "role": "user", 
                "content": f"""Please validate and enhance these extracted tables from page {page_number}:

Extracted Tables:
{tables_json}

Original Text Context:
{original_text[:2000]}...

Please:
1. Validate the table structure and data
2. Correct any obvious errors
3. Fill in missing data if possible
4. Ensure consistent formatting
5. Return the enhanced tables in the same JSON format"""
            }
        ]
        
        result = await self.chat_completion(messages, temperature=0.1)
        return result
    
    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

# Global client instance
_llm_client: Optional[OllamaClient] = None

async def get_llm_client() -> Optional[OllamaClient]:
    """Get or create the global LLM client instance."""
    global _llm_client
    if _llm_client is None:
        _llm_client = OllamaClient()
        # Check health on first use
        if not await _llm_client.health_check():
            logger.warning("LLM client health check failed. LLM features will be disabled.")
            _llm_client = None
    return _llm_client

async def cleanup_llm_client():
    """Cleanup the global LLM client."""
    global _llm_client
    if _llm_client:
        await _llm_client.close()
        _llm_client = None

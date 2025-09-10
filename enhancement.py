"""
LLM enhancement pipeline for table extraction.
Handles multi-modal input preparation and LLM processing.
"""

import base64
import json
import asyncio
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pdfplumber
from PIL import Image
import io

from config import logger, LLM_MAX_TOKENS, ENABLE_LLM
from llm_client import get_llm_client
from prompts import get_table_extraction_prompt, get_image_table_extraction_prompt

class MultiModalInput:
    """Handles preparation of multi-modal input for LLM processing."""
    
    def __init__(self, max_tokens: int = LLM_MAX_TOKENS):
        self.max_tokens = max_tokens
        self.estimated_tokens_per_char = 0.25  # Rough estimate for token counting
    
    def extract_text_from_pdf(self, pdf_path: Path) -> Dict[int, str]:
        """Extract text content from each page of a PDF."""
        page_texts = {}
        
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    # Clean up text
                    text = self._clean_text(text)
                    page_texts[page_num] = text
                    logger.info(f"Extracted {len(text)} characters from page {page_num}")
                    
        except Exception as exc:
            logger.error(f"Failed to extract text from PDF {pdf_path}: {exc}")
            
        return page_texts
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        if not text:
            return ""
        
        # Remove excessive whitespace
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line:  # Skip empty lines
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def image_to_base64(self, image_path: Path) -> Optional[str]:
        """Convert image to base64 string for LLM consumption."""
        try:
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
                logger.info(f"Converted image {image_path.name} to base64 ({len(image_data)} chars)")
                return image_data
        except Exception as exc:
            logger.error(f"Failed to convert image {image_path} to base64: {exc}")
            return None
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        return int(len(text) * self.estimated_tokens_per_char)
    
    def chunk_text(self, text: str, max_chunk_tokens: int = None) -> List[str]:
        """Split text into chunks that fit within token limits."""
        if max_chunk_tokens is None:
            max_chunk_tokens = self.max_tokens // 2  # Leave room for prompts and response
        
        chunks = []
        current_chunk = ""
        current_tokens = 0
        
        lines = text.split('\n')
        
        for line in lines:
            line_tokens = self.estimate_tokens(line)
            
            # If adding this line would exceed limit, save current chunk
            if current_tokens + line_tokens > max_chunk_tokens and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = line
                current_tokens = line_tokens
            else:
                current_chunk += line + '\n'
                current_tokens += line_tokens
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def prepare_page_input(
        self, 
        page_num: int, 
        text_content: str, 
        image_path: Optional[Path] = None,
        document_type: str = "PDF"
    ) -> Dict[str, Any]:
        """Prepare multi-modal input for a single page."""
        input_data = {
            "page_number": page_num,
            "document_type": document_type,
            "text_content": text_content,
            "text_tokens": self.estimate_tokens(text_content),
            "has_image": False,
            "image_base64": None
        }
        
        if image_path and image_path.exists():
            image_base64 = self.image_to_base64(image_path)
            if image_base64:
                input_data["has_image"] = True
                input_data["image_base64"] = image_base64
                input_data["image_path"] = str(image_path)
        
        return input_data
    
    def prepare_document_input(
        self, 
        pdf_path: Path, 
        preprocessed_images: List[str],
        document_type: str = "PDF"
    ) -> List[Dict[str, Any]]:
        """Prepare multi-modal input for entire document."""
        logger.info(f"Preparing multi-modal input for {document_type} document")
        
        # Extract text from PDF
        page_texts = self.extract_text_from_pdf(pdf_path)
        
        # Prepare input for each page
        page_inputs = []
        
        for page_num in sorted(page_texts.keys()):
            text_content = page_texts[page_num]
            
            # Find corresponding preprocessed image
            image_path = None
            for img_path in preprocessed_images:
                if f"page-{page_num:03d}" in img_path:
                    image_path = Path(img_path)
                    break
            
            page_input = self.prepare_page_input(
                page_num, text_content, image_path, document_type
            )
            page_inputs.append(page_input)
        
        logger.info(f"Prepared input for {len(page_inputs)} pages")
        return page_inputs

class LLMEnhancer:
    """Handles LLM-based table extraction and enhancement."""
    
    def __init__(self):
        self.input_preparer = MultiModalInput()
    
    async def extract_tables_with_llm(
        self, 
        page_inputs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Extract tables using LLM for all pages."""
        if not ENABLE_LLM:
            logger.info("LLM processing disabled")
            return []
        
        llm_client = await get_llm_client()
        if not llm_client:
            logger.warning("LLM client not available")
            return []
        
        all_tables = []
        
        for page_input in page_inputs:
            try:
                page_tables = await self._process_single_page(llm_client, page_input)
                all_tables.extend(page_tables)
            except Exception as exc:
                logger.error(f"Failed to process page {page_input['page_number']} with LLM: {exc}")
        
        logger.info(f"LLM extracted {len(all_tables)} tables total")
        return all_tables
    
    async def _process_single_page(
        self, 
        llm_client, 
        page_input: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Process a single page with LLM."""
        page_num = page_input["page_number"]
        document_type = page_input["document_type"]
        text_content = page_input["text_content"]
        
        # Try text-based extraction first
        tables = []
        
        if text_content and len(text_content.strip()) > 10:
            try:
                result = await llm_client.extract_tables_from_text(
                    text_content, page_num, document_type
                )
                if result and result.get("choices"):
                    content = result["choices"][0]["message"]["content"]
                    tables.extend(self._parse_llm_response(content, page_num))
            except Exception as exc:
                logger.warning(f"Text-based LLM extraction failed for page {page_num}: {exc}")
        
        # Try image-based extraction if available and no tables found from text
        if not tables and page_input["has_image"]:
            try:
                result = await llm_client.extract_tables_from_image(
                    page_input["image_path"], page_num, document_type
                )
                if result and result.get("choices"):
                    content = result["choices"][0]["message"]["content"]
                    tables.extend(self._parse_llm_response(content, page_num))
            except Exception as exc:
                logger.warning(f"Image-based LLM extraction failed for page {page_num}: {exc}")
        
        return tables
    
    def _parse_llm_response(self, content: str, page_num: int) -> List[Dict[str, Any]]:
        """Parse LLM response and extract tables."""
        try:
            # Try to extract JSON from response
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = content[start_idx:end_idx]
                data = json.loads(json_str)
                
                tables = data.get("tables", [])
                logger.info(f"Parsed {len(tables)} tables from LLM response for page {page_num}")
                return tables
            else:
                logger.warning(f"No valid JSON found in LLM response for page {page_num}")
                return []
                
        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse LLM JSON response for page {page_num}: {exc}")
            return []
        except Exception as exc:
            logger.error(f"Unexpected error parsing LLM response for page {page_num}: {exc}")
            return []
    
    async def enhance_tables_with_llm(
        self, 
        extracted_tables: List[Dict], 
        page_inputs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Enhance extracted tables using LLM validation."""
        if not ENABLE_LLM or not extracted_tables:
            return extracted_tables
        
        llm_client = await get_llm_client()
        if not llm_client:
            return extracted_tables
        
        try:
            # Group tables by page for context
            enhanced_tables = []
            
            for page_input in page_inputs:
                page_num = page_input["page_number"]
                page_tables = [t for t in extracted_tables if t.get("source_page") == page_num]
                
                if page_tables:
                    # Get text context for this page
                    text_context = page_input.get("text_content", "")
                    
                    # Enhance tables for this page
                    result = await llm_client.validate_and_enhance_tables(
                        page_tables, text_context, page_num
                    )
                    
                    if result and result.get("choices"):
                        content = result["choices"][0]["message"]["content"]
                        enhanced_page_tables = self._parse_enhanced_response(content, page_num)
                        enhanced_tables.extend(enhanced_page_tables)
                    else:
                        enhanced_tables.extend(page_tables)
                else:
                    enhanced_tables.extend(page_tables)
            
            logger.info(f"Enhanced {len(enhanced_tables)} tables with LLM")
            return enhanced_tables
            
        except Exception as exc:
            logger.error(f"LLM enhancement failed: {exc}")
            return extracted_tables
    
    def _parse_enhanced_response(self, content: str, page_num: int) -> List[Dict[str, Any]]:
        """Parse enhanced LLM response."""
        try:
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = content[start_idx:end_idx]
                data = json.loads(json_str)
                
                enhanced_tables = data.get("enhanced_tables", [])
                validation_notes = data.get("validation_notes", [])
                
                if validation_notes:
                    logger.info(f"LLM enhancement notes for page {page_num}: {validation_notes}")
                
                return enhanced_tables
            else:
                logger.warning(f"No valid JSON in enhanced response for page {page_num}")
                return []
                
        except Exception as exc:
            logger.error(f"Failed to parse enhanced LLM response for page {page_num}: {exc}")
            return []

# Global enhancer instance
_enhancer: Optional[LLMEnhancer] = None

def get_enhancer() -> LLMEnhancer:
    """Get or create the global LLM enhancer instance."""
    global _enhancer
    if _enhancer is None:
        _enhancer = LLMEnhancer()
    return _enhancer


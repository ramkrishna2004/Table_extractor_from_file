# Table Extraction System - Architectural Flow Documentation

## System Overview

This is a **Hybrid LLM + Non-LLM Table Extraction System** that processes PDF and image files to extract tabular data with >99% accuracy. The system combines traditional parsing methods (pdfplumber, Camelot, img2table) with local LLM enhancement (Ollama) for optimal performance and reliability.

## High-Level Architecture Flow

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   FastAPI       │    │   Backend       │
│   (React.js)    │◄──►│   (main.py)     │◄──►│   Processing    │
│   Port: 5173    │    │   Port: 8000    │    │   Pipeline      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Detailed Processing Flow

### 1. Input Ingestion Layer
**File**: `main.py` (lines 184-215)
**Purpose**: Receive and validate uploaded files

```
User Upload → FastAPI Endpoint → File Validation → Temporary Storage
     ↓
- Content type validation (PDF/PNG/JPEG)
- Size limit enforcement (50MB max)
- Filename sanitization
- Save to /tmp directory
- Generate operation ID for tracking
```

**Key Components**:
- `save_upload_to_tmp()` from `preprocessing.py`
- File size and type validation
- Operation ID generation for metrics tracking

### 2. Preprocessing Layer
**File**: `preprocessing.py`
**Purpose**: Convert and enhance input files for optimal extraction

```
PDF/Image → PDF-to-Image Conversion → Image Enhancement → Cached Output
     ↓
- PDF: Convert to high-resolution images (200 DPI)
- Image: Direct processing
- OpenCV enhancement (contrast, deskewing, resizing)
- Version-controlled caching (PREPROCESS_VERSION)
```

**Key Processes**:
- **PDF Processing**: `pdf_to_images()` - Converts PDF pages to PNG images
- **Image Enhancement**: `enhance_contrast_and_deskew()` - Improves image quality
- **Skew Detection**: Uses Hough transform for rotation correction
- **Resizing**: Pixel-count-based resizing to prevent oversized images
- **Caching**: Hash-based caching with version control

### 3. Smart Routing Layer
**File**: `routing.py`
**Purpose**: Analyze document complexity and decide processing strategy

```
Document Analysis → Complexity Scoring → Routing Decision → Strategy Selection
     ↓
- Table count estimation
- Layout complexity analysis
- Image quality assessment
- System load monitoring
- LLM availability check
```

**Routing Strategies**:
- **Simple** (complexity < 0.3): Traditional methods only
- **Hybrid** (0.3 ≤ complexity < 0.7): Both traditional + LLM
- **Complex** (complexity ≥ 0.7): LLM primary with traditional fallback

### 4. Traditional Extraction Layer
**File**: `extraction.py`
**Purpose**: Extract tables using traditional parsing methods

```
Preprocessed Images → Multi-Method Extraction → Result Aggregation
     ↓
- pdfplumber: Line-based table detection
- Camelot: Lattice + Stream modes with table area detection
- img2table: OCR-based extraction with Tesseract
```

**Extraction Methods**:
1. **pdfplumber**: 
   - Line-based strategy for ruled tables
   - Fallback to default extraction
   - Header detection and row normalization

2. **Camelot**:
   - Lattice mode for ruled tables
   - Stream mode for borderless tables
   - OpenCV-based table area detection

3. **img2table**:
   - Tesseract OCR integration
   - Implicit row detection
   - DataFrame conversion

### 5. LLM Enhancement Layer
**File**: `enhancement.py`, `llm_client.py`
**Purpose**: Enhance extraction using local LLM (Ollama)

```
Multi-Modal Input → LLM Processing → Table Extraction → Result Enhancement
     ↓
- Text extraction from PDF
- Base64 image encoding
- Structured prompts for table extraction
- Validation and enhancement
```

**LLM Processing**:
1. **Multi-Modal Input Preparation**:
   - Extract text content from PDF pages
   - Convert images to base64
   - Structure input for LLM consumption

2. **LLM Extraction**:
   - Text-based table extraction
   - Image-based table extraction (vision model)
   - Structured JSON response parsing

3. **Enhancement**:
   - Validate extracted tables
   - Correct errors and fill missing data
   - Ensure consistent formatting

### 6. Result Comparison & Merging Layer
**File**: `result_comparison.py`
**Purpose**: Intelligently merge results from multiple extraction methods

```
Multiple Results → Similarity Analysis → Duplicate Detection → Smart Merging
     ↓
- Confidence scoring for each result
- Similarity calculation between results
- Duplicate detection and removal
- Intelligent merging of similar results
```

**Merging Process**:
1. **Confidence Scoring**: Based on structure, completeness, header quality, row consistency
2. **Similarity Analysis**: Compare headers and rows between results
3. **Duplicate Detection**: Remove exact duplicates
4. **Smart Merging**: Combine similar results to maximize data completeness

### 7. Validation & Quality Assurance Layer
**File**: `validation.py`
**Purpose**: Validate extracted tables and calculate quality metrics

```
Raw Results → Schema Validation → Quality Metrics → Business Rules → Final Validation
     ↓
- Pydantic schema validation
- Structure consistency checks
- Data completeness analysis
- Business rule validation (numeric columns, dates)
```

**Validation Checks**:
- **Schema Validation**: Pydantic model compliance
- **Structure Validation**: Header/row consistency
- **Data Quality**: Empty cells, duplicates, formatting
- **Business Rules**: Numeric columns, date formats

### 8. Caching Layer
**File**: `caching.py`
**Purpose**: Cache LLM results to avoid reprocessing

```
Document Hash → Cache Lookup → Hit/Miss Decision → Result Storage
     ↓
- Hash-based document identification
- TTL-based cache expiration
- Size-based cache eviction
- Performance monitoring
```

**Cache Features**:
- Document hash generation (file + preprocessing info)
- TTL-based expiration (24 hours default)
- Size-based eviction (500MB max)
- Hit/miss statistics

### 9. Metrics & Monitoring Layer
**File**: `metrics.py`, `system_monitor.py`
**Purpose**: Track performance and system health

```
Operation Tracking → Performance Metrics → Quality Logging → System Monitoring
     ↓
- Operation timing and success rates
- Quality metrics calculation
- System load monitoring
- A/B testing framework
```

**Monitoring Components**:
- **Performance Metrics**: Timing, success rates, confidence scores
- **Quality Metrics**: Structure consistency, data completeness
- **System Monitoring**: CPU, memory, load balancing
- **A/B Testing**: Strategy comparison and optimization

### 10. Output Generation Layer
**File**: `main.py` (lines 487-520)
**Purpose**: Generate final JSON response

```
Validated Tables → Response Assembly → JSON Serialization → Client Response
     ↓
- Table renumbering and sorting
- Quality metrics inclusion
- Routing information
- Operation metadata
```

## Data Flow Diagram

```
┌─────────────┐
│   Upload    │
│   (PDF/IMG) │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ Validation  │
│ & Storage   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│Preprocessing│
│& Enhancement│
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   Routing   │
│  Decision   │
└──────┬──────┘
       │
       ▼
┌─────────────┐    ┌─────────────┐
│Traditional  │    │    LLM      │
│ Extraction  │    │Enhancement  │
└──────┬──────┘    └──────┬──────┘
       │                  │
       └──────────┬───────┘
                  │
                  ▼
┌─────────────┐
│ Comparison  │
│ & Merging   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ Validation  │
│ & Quality   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   Output    │
│ Generation  │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   JSON      │
│ Response    │
└─────────────┘
```

## Layer-by-Layer Processing Details

### Layer 1: Input Ingestion
- **Input**: File upload (PDF/PNG/JPEG)
- **Processing**: Validation, sanitization, temporary storage
- **Output**: Saved file path, metadata, operation ID
- **Key Files**: `main.py`, `preprocessing.py`

### Layer 2: Preprocessing
- **Input**: Raw file
- **Processing**: PDF→image conversion, image enhancement, caching
- **Output**: Enhanced images, preprocessing metadata
- **Key Files**: `preprocessing.py`

### Layer 3: Smart Routing
- **Input**: Document metadata, system state
- **Processing**: Complexity analysis, routing decision
- **Output**: Processing strategy, estimated time
- **Key Files**: `routing.py`

### Layer 4: Traditional Extraction
- **Input**: Preprocessed images, PDF path
- **Processing**: Multi-method table extraction
- **Output**: Raw table data from 3 methods
- **Key Files**: `extraction.py`

### Layer 5: LLM Enhancement
- **Input**: Multi-modal data (text + images)
- **Processing**: LLM-based extraction and enhancement
- **Output**: Enhanced table data
- **Key Files**: `enhancement.py`, `llm_client.py`

### Layer 6: Result Comparison
- **Input**: Multiple extraction results
- **Processing**: Similarity analysis, merging, deduplication
- **Output**: Unified, high-quality results
- **Key Files**: `result_comparison.py`

### Layer 7: Validation
- **Input**: Merged results
- **Processing**: Schema validation, quality metrics
- **Output**: Validated tables with quality scores
- **Key Files**: `validation.py`

### Layer 8: Caching
- **Input**: Document hash, extraction results
- **Processing**: Cache lookup/storage, TTL management
- **Output**: Cached results or cache miss
- **Key Files**: `caching.py`

### Layer 9: Metrics
- **Input**: Operation data, performance metrics
- **Processing**: Metrics collection, quality logging
- **Output**: Performance statistics, quality reports
- **Key Files**: `metrics.py`, `system_monitor.py`

### Layer 10: Output
- **Input**: Validated tables, metadata
- **Processing**: Response assembly, JSON serialization
- **Output**: Final API response
- **Key Files**: `main.py`

## Configuration & Dependencies

### Core Dependencies
- **FastAPI**: Web framework
- **pdfplumber**: PDF text/table extraction
- **Camelot**: Advanced PDF table extraction
- **img2table**: OCR-based table extraction
- **OpenCV**: Image processing
- **Pydantic**: Data validation
- **httpx**: Async HTTP client for LLM

### LLM Configuration
- **Endpoint**: `http://192.168.0.181:1234`
- **Model**: `qwen/qwen2.5-vl-7b` (vision-language model)
- **Timeout**: 1000 seconds
- **Temperature**: 0.1 (low for consistent extraction)

### System Configuration
- **Max Upload Size**: 50MB
- **Cache TTL**: 24 hours
- **Cache Size Limit**: 500MB
- **Preprocessing Version**: v2 (for cache invalidation)

## Performance Characteristics

### Processing Times
- **Simple Documents**: 10-15 seconds
- **Medium Complexity**: 20-30 seconds
- **Complex Documents**: 30-40 seconds

### Accuracy Targets
- **Overall Target**: >99% accuracy
- **Traditional Methods**: 70-80% accuracy
- **LLM Enhancement**: 90-95% accuracy
- **Hybrid Approach**: >99% accuracy

### System Load Management
- **Load Balancing**: Automatic based on system metrics
- **Fallback Mechanisms**: Traditional-only when LLM unavailable
- **Resource Monitoring**: CPU, memory, operation queue

## Error Handling & Resilience

### Fallback Strategies
1. **LLM Unavailable**: Fall back to traditional methods
2. **Extraction Failure**: Try alternative methods
3. **Validation Errors**: Log issues, return partial results
4. **System Overload**: Queue management, load balancing

### Error Recovery
- **Retry Logic**: Built into LLM client
- **Graceful Degradation**: Continue with available methods
- **Comprehensive Logging**: All errors logged with context
- **User Feedback**: Error details in API response

## Monitoring & Observability

### Metrics Collected
- **Performance**: Processing times, success rates
- **Quality**: Confidence scores, validation results
- **System**: CPU, memory, load metrics
- **Business**: Table counts, accuracy rates

### Logging
- **Structured Logging**: JSON format for analysis
- **Quality Logs**: Separate file for quality metrics
- **Performance Logs**: Detailed timing information
- **Error Logs**: Comprehensive error tracking

### Alerting
- **System Alerts**: High load, memory usage
- **Quality Alerts**: Low accuracy, validation failures
- **Performance Alerts**: Slow processing, timeouts

This architecture provides a robust, scalable, and highly accurate table extraction system that combines the speed of traditional methods with the intelligence of modern LLM technology.

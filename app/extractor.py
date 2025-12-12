"""
Text extraction module for cleaning HTML and extracting readable text.
Follows SOLID principles with clean OOP design.
"""
from bs4 import BeautifulSoup, Comment
from typing import List, Dict, Optional, Set
import re
import logging


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HTMLCleaner:
    """
    Single Responsibility: Removes unwanted HTML elements.
    Follows Single Responsibility Principle.
    """
    
    # Common selectors for navigation, footer, and non-content elements
    NAVBAR_SELECTORS = [
        'nav', 'header', '[role="navigation"]',
        '.navbar', '.nav', '.navigation', '.menu',
        '#navbar', '#nav', '#navigation', '#menu'
    ]
    
    FOOTER_SELECTORS = [
        'footer', '[role="contentinfo"]',
        '.footer', '.site-footer',
        '#footer', '#site-footer'
    ]
    
    COOKIE_BANNER_SELECTORS = [
        '[id*="cookie"]', '[class*="cookie"]',
        '[id*="consent"]', '[class*="consent"]',
        '[id*="gdpr"]', '[class*="gdpr"]',
        '.cookie-banner', '#cookie-banner'
    ]
    
    NON_CONTENT_SELECTORS = [
        'script', 'style', 'meta', 'link', 'noscript',
        'iframe', 'embed', 'object', 'svg',
        '[hidden]', '[style*="display: none"]'
    ]
    
    def __init__(self):
        """Initialize the HTML cleaner."""
        self._soup: Optional[BeautifulSoup] = None
    
    def clean(self, html_content: str) -> BeautifulSoup:
        """
        Clean HTML by removing unwanted elements.
        
        Args:
            html_content: Raw HTML string
            
        Returns:
            Cleaned BeautifulSoup object
        """
        self._soup = BeautifulSoup(html_content, 'html.parser')
        
        self._remove_comments()
        self._remove_non_content_elements()
        self._remove_navigation_elements()
        self._remove_footer_elements()
        self._remove_cookie_banners()
        
        return self._soup
    
    def _remove_comments(self) -> None:
        """Remove HTML comments."""
        comments = self._soup.find_all(string=lambda text: isinstance(text, Comment))
        for comment in comments:
            comment.extract()
    
    def _remove_non_content_elements(self) -> None:
        """Remove script, style, and other non-content elements."""
        for selector in self.NON_CONTENT_SELECTORS:
            elements = self._soup.select(selector)
            for element in elements:
                element.decompose()
    
    def _remove_navigation_elements(self) -> None:
        """Remove navigation bars and menus."""
        for selector in self.NAVBAR_SELECTORS:
            elements = self._soup.select(selector)
            for element in elements:
                element.decompose()
    
    def _remove_footer_elements(self) -> None:
        """Remove footer elements."""
        for selector in self.FOOTER_SELECTORS:
            elements = self._soup.select(selector)
            for element in elements:
                element.decompose()
    
    def _remove_cookie_banners(self) -> None:
        """Remove cookie consent banners."""
        for selector in self.COOKIE_BANNER_SELECTORS:
            elements = self._soup.select(selector)
            for element in elements:
                element.decompose()


class TextCleaner:
    """
    Single Responsibility: Cleans extracted text.
    Follows Single Responsibility Principle.
    """
    
    # Patterns for noise removal
    NOISE_PATTERNS = [
        (r'\s+', ' '),  # Multiple whitespace to single space
        (r'\n{3,}', '\n\n'),  # Multiple newlines to double newline
        (r'^\s+|\s+$', ''),  # Leading/trailing whitespace per line
    ]
    
    def __init__(self):
        """Initialize the text cleaner."""
        pass
    
    def clean(self, text: str) -> str:
        """
        Clean extracted text by removing noise and empty lines.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Apply noise removal patterns
        cleaned = text
        for pattern, replacement in self.NOISE_PATTERNS:
            cleaned = re.sub(pattern, replacement, cleaned, flags=re.MULTILINE)
        
        # Remove empty lines
        lines = [line.strip() for line in cleaned.split('\n')]
        lines = [line for line in lines if line]
        
        # Join and final cleanup
        cleaned = '\n'.join(lines)
        return cleaned.strip()
    
    def is_valid_text(self, text: str, min_length: int = 10) -> bool:
        """
        Check if text is valid (not too short or empty).
        
        Args:
            text: Text to validate
            min_length: Minimum valid length
            
        Returns:
            True if text is valid
        """
        return len(text.strip()) >= min_length


class ContentExtractor:
    """
    Main extractor class that orchestrates HTML cleaning and text extraction.
    Follows Dependency Inversion Principle - depends on abstractions.
    Uses composition for flexibility.
    """
    
    def __init__(
        self,
        html_cleaner: Optional[HTMLCleaner] = None,
        text_cleaner: Optional[TextCleaner] = None
    ):
        """
        Initialize the content extractor with dependencies.
        
        Args:
            html_cleaner: HTML cleaner instance (injected dependency)
            text_cleaner: Text cleaner instance (injected dependency)
        """
        self._html_cleaner = html_cleaner or HTMLCleaner()
        self._text_cleaner = text_cleaner or TextCleaner()
    
    def extract_text(self, html_content: str) -> str:
        """
        Extract clean text from HTML content.
        
        Args:
            html_content: Raw HTML string
            
        Returns:
            Clean text string
        """
        # Clean HTML
        cleaned_soup = self._html_cleaner.clean(html_content)
        
        # Extract visible text only
        text = cleaned_soup.get_text(separator='\n', strip=True)
        
        # Clean the extracted text
        cleaned_text = self._text_cleaner.clean(text)
        
        return cleaned_text
    
    def extract_from_page(self, page_data: Dict[str, str]) -> Dict[str, any]:
        """
        Extract text from a crawled page (with URL and title).
        
        Args:
            page_data: Dictionary with 'url', 'title', and 'html' keys
            
        Returns:
            Dictionary with 'url', 'title', 'text', and 'text_length'
        """
        url = page_data.get('url', '')
        title = page_data.get('title', 'No title')
        html = page_data.get('html', '')
        
        # Extract clean text
        text = self.extract_text(html)
        
        return {
            'url': url,
            'title': title,
            'text': text,
            'text_length': len(text)
        }
    
    def extract_from_pages(self, pages: List[Dict[str, str]]) -> List[Dict[str, any]]:
        """
        Extract text from multiple crawled pages.
        
        Args:
            pages: List of page dictionaries with 'url', 'title', 'html'
            
        Returns:
            List of dictionaries with 'url', 'title', 'text', 'text_length'
        """
        extracted_pages = []
        
        for i, page in enumerate(pages, 1):
            try:
                extracted = self.extract_from_page(page)
                extracted_pages.append(extracted)
                
                # Log progress
                logger.info(
                    f"Extracted [{i}/{len(pages)}]: {extracted['url']} "
                    f"(Text length: {extracted['text_length']} chars)"
                )
            except Exception as e:
                logger.error(f"Error extracting from {page.get('url', 'unknown')}: {e}")
                continue
        
        return extracted_pages
    
    def log_sample_texts(self, extracted_pages: List[Dict[str, any]], sample_size: int = 3) -> None:
        """
        Log cleaned text for a few sample pages (for testing).
        
        Args:
            extracted_pages: List of extracted page dictionaries
            sample_size: Number of pages to log
        """
        sample_size = min(sample_size, len(extracted_pages))
        
        logger.info("=" * 80)
        logger.info(f"LOGGING CLEANED TEXT FOR {sample_size} SAMPLE PAGES")
        logger.info("=" * 80)
        
        for i, page in enumerate(extracted_pages[:sample_size], 1):
            logger.info(f"\n--- Sample {i} ---")
            logger.info(f"URL: {page['url']}")
            logger.info(f"Title: {page['title']}")
            logger.info(f"Text Length: {page['text_length']} characters")
            logger.info(f"\nCleaned Text Preview (first 500 chars):")
            logger.info("-" * 80)
            
            text_preview = page['text'][:500]
            if len(page['text']) > 500:
                text_preview += "..."
            
            logger.info(text_preview)
            logger.info("-" * 80)
        
        logger.info("=" * 80)


# Convenience class for backward compatibility
class TextExtractor(ContentExtractor):
    """
    Legacy class name for backward compatibility.
    Delegates to ContentExtractor.
    """
    
    def __init__(self):
        """Initialize with default dependencies."""
        super().__init__()


if __name__ == "__main__":
    # Example usage and testing
    extractor = ContentExtractor()
    
    # Sample HTML with navbar, footer, and cookie banner
    sample_html = """
    <html>
        <head><title>Test Page</title></head>
        <body>
            <nav class="navbar">Navigation Menu</nav>
            <header>Site Header</header>
            <main>
                <h1>Welcome</h1>
                <p>This is a test paragraph with actual content.</p>
                <p>Another paragraph here with more information.</p>
            </main>
            <div class="cookie-banner">Accept Cookies</div>
            <footer>Site Footer</footer>
            <script>console.log('ignore this');</script>
        </body>
    </html>
    """
    
    # Extract text
    extracted_text = extractor.extract_text(sample_html)
    print("Extracted text:")
    print(extracted_text)
    print("\n" + "="*80)
    
    # Test with page data structure (from crawler)
    sample_page = {
        'url': 'https://example.com/test',
        'title': 'Test Page',
        'html': sample_html
    }
    
    extracted_page = extractor.extract_from_page(sample_page)
    print("\nExtracted page data:")
    print(f"URL: {extracted_page['url']}")
    print(f"Title: {extracted_page['title']}")
    print(f"Text Length: {extracted_page['text_length']}")
    print(f"\nText Preview:\n{extracted_page['text'][:200]}...")

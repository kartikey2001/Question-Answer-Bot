"""
Text extraction module for cleaning HTML and extracting readable text.
"""
from bs4 import BeautifulSoup
from typing import Optional
import re


class TextExtractor:
    """Extracts clean text from HTML content."""
    
    def __init__(self):
        """Initialize the text extractor."""
        pass
    
    def clean_html(self, html_content: str) -> str:
        """
        Remove unwanted HTML elements and clean the content.
        
        Args:
            html_content: Raw HTML string
            
        Returns:
            Cleaned HTML string
        """
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements (they don't contain readable text)
        for script in soup(["script", "style", "meta", "link", "noscript"]):
            script.decompose()  # Remove completely
        
        # Remove comments
        from bs4 import Comment
        comments = soup.find_all(string=lambda text: isinstance(text, Comment))
        for comment in comments:
            comment.extract()
        
        return str(soup)
    
    def extract_text(self, html_content: str) -> str:
        """
        Extract readable text from HTML content.
        
        Args:
            html_content: HTML string (can be raw or cleaned)
            
        Returns:
            Clean text string
        """
        # First clean the HTML
        cleaned_html = self.clean_html(html_content)
        soup = BeautifulSoup(cleaned_html, 'html.parser')
        
        # Get all text content
        text = soup.get_text()
        
        # Clean up the text
        text = self.clean_text(text)
        
        return text
    
    def clean_text(self, text: str) -> str:
        """
        Clean extracted text by removing extra whitespace and formatting.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Replace multiple whitespace with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split('\n')]
        
        # Remove empty lines
        lines = [line for line in lines if line]
        
        # Join lines back together
        text = '\n'.join(lines)
        
        # Final cleanup - remove excessive blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def extract_from_file(self, filepath: str) -> Optional[str]:
        """
        Extract text from an HTML file.
        
        Args:
            filepath: Path to HTML file
            
        Returns:
            Extracted text or None if file can't be read
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                html_content = f.read()
            return self.extract_text(html_content)
        except Exception as e:
            print(f"Error reading file {filepath}: {e}")
            return None
    
    def extract_from_url_content(self, url: str, html_content: str) -> dict:
        """
        Extract text from HTML content with URL metadata.
        
        Args:
            url: Source URL
            html_content: HTML content
            
        Returns:
            Dictionary with 'url' and 'text' keys
        """
        text = self.extract_text(html_content)
        
        return {
            'url': url,
            'text': text,
            'text_length': len(text)
        }


if __name__ == "__main__":
    # Example usage
    extractor = TextExtractor()
    
    # Example HTML
    sample_html = """
    <html>
        <head><title>Test Page</title></head>
        <body>
            <h1>Welcome</h1>
            <p>This is a test paragraph.</p>
            <script>console.log('ignore this');</script>
            <p>Another paragraph here.</p>
        </body>
    </html>
    """
    
    extracted_text = extractor.extract_text(sample_html)
    print("Extracted text:")
    print(extracted_text)


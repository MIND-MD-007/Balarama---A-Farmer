import sys
import os
import unittest
import requests
import time
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def mock_cache_data(*args, **kwargs):
    def decorator(func):
        return func
    return decorator

# Mock Streamlit
mock_streamlit = Mock()
mock_streamlit.cache_data = mock_cache_data

with patch.dict('sys.modules', {'streamlit': mock_streamlit}):
    from balarama_app.llm import query_llama, CONNECTION_ERROR_MSG, TIMEOUT_ERROR_MSG
    from balarama_app.memory import ChatMemory
    from balarama_app.persona import BASIS_PERSONA

class TestBalarama(unittest.TestCase):
    def setUp(self):
        """Setup test environment"""
        self.memory = ChatMemory(max_context=5)
        self.memory.clear()
        self.test_message = "test message"
        self.mock_response = "mock response"
        self.maxDiff = None

    def tearDown(self):
        """Cleanup after tests"""
        self.memory.clear()

    def test_memory_operations(self):
        """Test memory operations"""
        # Test adding messages
        self.memory.add("user", "Hello")
        self.memory.add("assistant", "Hi")
        history = self.memory.get_history()
        self.assertEqual(len(history), 2)

        # Test context window
        for i in range(5):
            self.memory.add("user", f"msg{i}")
        context = self.memory.get_recent_context(3)
        self.assertEqual(len(context), 3)
        self.assertEqual(context[-1]["content"], "msg4")

        # Test clear
        self.memory.clear()
        self.assertEqual(len(self.memory.get_history()), 0)

    def test_memory_advanced(self):
        """Test advanced memory operations"""
        # Test memory order preservation
        messages = ["msg1", "msg2", "msg3"]
        for msg in messages:
            self.memory.add("user", msg)
        history = self.memory.get_history()
        self.assertEqual([msg["content"] for msg in history], messages)

        # Test role alternation
        self.memory.clear()
        self.memory.add("user", "Hello")
        self.memory.add("assistant", "Hi")
        history = self.memory.get_history()
        self.assertEqual([msg["role"] for msg in history], ["user", "assistant"])

    def test_memory_persistence(self):
        """Test chat history persistence"""
        # Test save and load
        self.memory.add("user", "Test persistence")
        self.memory.add("assistant", "Testing save")
        self.memory._save_history()

        # Create new memory instance
        new_memory = ChatMemory(max_context=5)
        loaded_history = new_memory.get_history()[-2:]
        
        # Compare only role and content
        self.assertEqual(
            [(msg["role"], msg["content"]) for msg in loaded_history],
            [
                ("user", "Test persistence"),
                ("assistant", "Testing save")
            ]
        )

    @patch('balarama_app.llm.requests.post')
    def test_llm_query_success(self, mock_post):
        """Test successful LLM query"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"message": {"content": self.mock_response}}
        mock_post.return_value = mock_response

        messages = [{"role": "user", "content": self.test_message}]
        response = query_llama(messages)
        self.assertEqual(response, self.mock_response)
        mock_post.assert_called_once()

    @patch('balarama_app.llm.requests.post')
    def test_llm_query_timeout(self, mock_post):
        """Test LLM query timeout"""
        mock_post.side_effect = requests.exceptions.Timeout("Request timed out")
        messages = [{"role": "user", "content": self.test_message}]
        response = query_llama(messages)  # Fixed typo: query_llma -> query_llama
        self.assertEqual(response, TIMEOUT_ERROR_MSG)

    @patch('balarama_app.llm.requests.post')
    def test_llm_query_connection_error(self, mock_post):
        """Test LLM connection error"""
        mock_post.side_effect = requests.exceptions.ConnectionError("Test error")
        messages = [{"role": "user", "content": self.test_message}]
        response = query_llama(messages)
        self.assertEqual(response, CONNECTION_ERROR_MSG)

    @patch('balarama_app.llm.requests.post')
    def test_llm_invalid_response(self, mock_post):
        """Test handling of invalid LLM response"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"invalid": "format"}
        mock_post.return_value = mock_response

        messages = [{"role": "user", "content": self.test_message}]
        response = query_llama(messages)
        self.assertIn("⚠️ Error", response)

    @patch('balarama_app.llm.requests.post')
    def test_llm_http_error(self, mock_post):
        """Test HTTP error handling"""
        mock_post.return_value.status_code = 500
        mock_post.return_value.raise_for_status.side_effect = requests.exceptions.HTTPError("500 Server Error")
        
        messages = [{"role": "user", "content": self.test_message}]
        response = query_llama(messages)
        self.assertIn("⚠️", response)
        self.assertIn("500", response)

    @patch('balarama_app.llm.requests.post')
    def test_llm_large_response(self, mock_post):
        """Test handling of large responses"""
        large_response = "x" * 10000  # 10KB response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"message": {"content": large_response}}
        mock_post.return_value = mock_response

        messages = [{"role": "user", "content": self.test_message}]
        response = query_llama(messages)
        self.assertEqual(response, large_response)

    @patch('balarama_app.llm.requests.post')
    def test_llm_empty_response(self, mock_post):
        """Test handling of empty responses"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"message": {"content": ""}}
        mock_post.return_value = mock_response

        messages = [{"role": "user", "content": self.test_message}]
        response = query_llama(messages)
        self.assertIn("⚠️", response)

    def test_memory_timestamps(self):
        """Test message timestamp handling"""
        self.memory.clear()
        self.memory.add("user", "Test timestamp")
        history = self.memory.get_history()
        self.assertTrue(
            isinstance(history[-1].get("timestamp"), datetime),
            "Message should have timestamp"
        )

    def test_memory_performance(self):
        """Test memory operations performance"""
        start_time = time.time()
        
        # Add 1000 messages
        for i in range(1000):
            self.memory.add("user", f"Performance test message {i}")
        
        add_time = time.time() - start_time
        self.assertLess(add_time, 2.0, "Adding 1000 messages took too long")

        # Test retrieval performance
        start_time = time.time()
        history = self.memory.get_history()
        get_time = time.time() - start_time
        self.assertLess(get_time, 0.1, "Retrieving history took too long")

    def test_memory_concurrent_access(self):
        """Test memory with concurrent access patterns"""
        memory1 = ChatMemory(max_context=5)
        memory2 = ChatMemory(max_context=5)

        # Add messages to both instances
        memory1.add("user", "Test message 1")
        memory2.add("user", "Test message 2")

        # Verify independent operation
        self.assertNotEqual(
            memory1.get_history(),
            memory2.get_history(),
            "Memory instances should be independent"
        )

    def test_unicode_handling(self):
        """Test handling of Unicode messages"""
        test_messages = [
            "नमस्ते", # Hindi
            "வணக்கம்", # Tamil
            "హలో", # Telugu
            "ಹಲೋ", # Kannada
            "🌾 👨‍🌾 🚜" # Emojis
        ]

        for msg in test_messages:
            self.memory.add("user", msg)
            history = self.memory.get_history()
            self.assertEqual(history[-1]["content"], msg)

if __name__ == '__main__':
    unittest.main(verbosity=2)
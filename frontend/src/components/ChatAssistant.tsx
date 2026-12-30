import React, { useState, useRef, useEffect } from 'react';
import { v4 as uuidv4 } from 'uuid';
import { Send, Trash2, Bot, User, Loader2 } from 'lucide-react';
import { Card, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Avatar, AvatarImage, AvatarFallback } from '@/components/ui/avatar';
import { ScrollArea } from '@/components/ui/scroll-area';
import { useLanguage } from '@/utils/languageContext';
import { useAuth } from '@/utils/authContext';
import { ChatMessage } from '@/utils/types';
import { useNavigate } from 'react-router-dom';
import { OpenAI } from 'openai';

export const openai = new OpenAI({
  apiKey: import.meta.env.VITE_OPENAI_API_KEY,
  dangerouslyAllowBrowser: true,   // <–– *know the risk*
});

export const ChatAssistant = () => {
  const { t } = useLanguage();
  const navigate = useNavigate();
  const { user } = useAuth();
  const threadId = useRef<string | null>(null);
  const [selectedLanguage, setSelectedLanguage] = useState<'uzbek' | 'russian'>('russian');

  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: uuidv4(),
      role: 'assistant',
      content: 'Здравствуйте! Добро пожаловать в SoliqSmart. Как я могу помочь вам с вопросами о налогах сегодня?',
      timestamp: new Date(),
    },
  ]);

  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [hasAskedQuestion, setHasAskedQuestion] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    scrollToBottom();
  }, [messages]);


  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const handleLanguageChange = (language: 'uzbek' | 'russian') => {
    setSelectedLanguage(language);
    // Reset the thread when language changes
    threadId.current = null;

    const welcomeMessage = language === 'uzbek'
      ? 'Assalomu alaykum! SoliqSmartga xush kelibsiz. Bugun soliq masalalari bo\'yicha qanday yordam bera olaman?'
      : 'Здравствуйте! Добро пожаловать в SoliqSmart. Как я могу помочь вам с вопросами о налогах сегодня?';

    setMessages([
      {
        id: uuidv4(),
        role: 'assistant',
        content: welcomeMessage,
        timestamp: new Date(),
      },
    ]);
    setHasAskedQuestion(false);
  };

  const handleSendMessage = async () => {
    if (input.trim() === '') return;

    const userMessage: ChatMessage = {
      id: uuidv4(),
      role: 'user',
      content: input.trim(),
      timestamp: new Date(),
    };

    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setLoading(true);

    try {
      // Create a thread if one doesn't exist
      if (!threadId.current) {
        const thread = await openai.beta.threads.create();
        threadId.current = thread.id;
      }

      // Add user message to the thread
      await openai.beta.threads.messages.create(threadId.current, {
        role: "user",
        content: input.trim(),
      });

      // Run the assistant with streaming enabled
      const assistantId = selectedLanguage === 'uzbek'
        ? import.meta.env.VITE_OPENAI_ASSISTANT_ID_UZBEK
        : import.meta.env.VITE_OPENAI_ASSISTANT_ID_RUSSIAN;

      const run = await openai.beta.threads.runs.create(threadId.current, {
        assistant_id: assistantId,
        stream: true,
      });

      // Initial assistant message placeholder
      const assistantMessageId = uuidv4();
      setMessages(prev => [
        ...prev,
        {
          id: assistantMessageId,
          role: 'assistant',
          content: '',
          timestamp: new Date(),
        }
      ]);

      // Stream the response
      for await (const event of run) {
        if (event.event === "thread.message.delta") {
          const delta = (event.data.delta.content[0] as any).text?.value ?? "";

          // Update the assistant message with new content
          setMessages(prev =>
            prev.map(msg =>
              msg.id === assistantMessageId
                ? { ...msg, content: msg.content + delta }
                : msg
            )
          );
        }
      }
    } catch (error) {
      console.error('Error generating response:', error);

      // Add an error message
      setMessages(prev => [
        ...prev,
        {
          id: uuidv4(),
          role: 'assistant',
          content: 'Sorry, I encountered an error while processing your request. Please try again later.',
          timestamp: new Date(),
        }
      ]);
    } finally {
      setLoading(false);

      // Focus back on textarea after sending
      setTimeout(() => {
        textareaRef.current?.focus();
      }, 0);
    }
  };

  const handleClearChat = async () => {
    // Reset the thread
    threadId.current = null;

    setMessages([
      {
        id: uuidv4(),
        role: 'assistant',
        content: 'Chat cleared. How can I help you with your tax questions today?',
        timestamp: new Date(),
      },
    ]);
    setHasAskedQuestion(false);
  };

  return (
    <div className="flex flex-col w-full max-w-[60rem] mx-auto h-[600px] gap-4">
      <div className="flex justify-end gap-2 mb-2">
        <Button
          variant={selectedLanguage === 'uzbek' ? 'default' : 'outline'}
          onClick={() => handleLanguageChange('uzbek')}
          className="text-sm h-8"
        >
          O'zbekcha
        </Button>
        <Button
          variant={selectedLanguage === 'russian' ? 'default' : 'outline'}
          onClick={() => handleLanguageChange('russian')}
          className="text-sm h-8"
        >
          Русский
        </Button>
      </div>

      <Card className="flex-grow relative overflow-hidden">
        <ScrollArea className="h-[calc(600px-120px)] p-4">
          <div className="space-y-4 mt-16">
            {messages.map((message) => (
              <div
                key={message.id}
                className={`flex items-start gap-3 ${message.role === 'assistant' ? '' : 'flex-row-reverse'}`}
              >
                <Avatar className={message.role === 'assistant' ? 'bg-primary/20' : 'bg-secondary'}>
                  <AvatarFallback>
                    {message.role === 'assistant' ? <Bot size={18} /> : <User size={18} />}
                  </AvatarFallback>
                </Avatar>

                <div className={`rounded-lg p-3 max-w-[80%] ${message.role === 'assistant'
                  ? 'bg-secondary text-secondary-foreground'
                  : 'bg-primary text-primary-foreground ml-auto'
                  }`}>
                  <p className="whitespace-pre-line">{message.content}</p>
                  <div className="text-xs opacity-70 mt-1">
                    {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                  </div>
                </div>
              </div>
            ))}
            {loading && (
              <div className="flex items-start gap-3">
                <Avatar className="bg-primary/20">
                  <AvatarFallback>
                    <Bot size={18} />
                  </AvatarFallback>
                </Avatar>
                <div className="rounded-lg p-4 bg-secondary text-secondary-foreground">
                  <Loader2 className="w-4 h-4 animate-spin" />
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        </ScrollArea>
      </Card>

      <div className="flex items-start gap-2">
        <Textarea
          ref={textareaRef}
          value={input}
          onChange={handleInputChange}
          onKeyDown={handleKeyDown}
          placeholder={t('chatPlaceholder')}
          className="flex-grow resize-none min-h-[60px]"
          rows={4}
        />
        <div className="flex items-start gap-2">
          <Button onClick={handleSendMessage} className="aspect-square" size="icon">
            <Send size={18} />
          </Button>

          <Button
            onClick={handleClearChat}
            variant="outline"
            className=" aspect-square"
            size="icon"
          >
            <Trash2 size={18} />
          </Button>
        </div>
      </div>
    </div>
  );
};

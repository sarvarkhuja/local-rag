
import React from 'react';
import { Navbar } from '@/components/Navbar';
import { ChatAssistant } from '@/components/ChatAssistant';
import { useLanguage } from '@/utils/languageContext';

const Chat = () => {
  const { t } = useLanguage();

  return (
    <div className="min-h-screen bg-background">
      <Navbar />
      <main className="page-container pt-32">
        <div className="mb-10 text-center">
          <h1 className="section-title">{t('chatTitle')}</h1>
          <p className="section-subtitle">{t('chatSubtitle')}</p>
        </div>
        <ChatAssistant />
      </main>
    </div>
  );
};

export default Chat;

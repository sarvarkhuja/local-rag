
import React from 'react';
import { Button } from "@/components/ui/button";
import { Link } from 'react-router-dom';
import { useLanguage } from '@/utils/languageContext';
import { ArrowRight } from 'lucide-react';

export const Hero: React.FC = () => {
  const { t } = useLanguage();

  return (
    <div className="relative overflow-hidden">
      {/* Background elements */}
      <div className="absolute inset-0 z-0">
        <div className="absolute right-0 top-1/4 w-1/2 h-1/2 bg-primary/5 rounded-full blur-3xl transform -translate-y-1/4"></div>
        <div className="absolute left-10 bottom-0 w-1/3 h-1/3 bg-blue-100/30 dark:bg-blue-900/20 rounded-full blur-2xl"></div>
      </div>
      
      <div className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-32 pb-20 lg:pt-40 lg:pb-28 flex flex-col items-center text-center">
        <div className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-primary/10 text-primary mb-6 animate-fade-in">
          <span className="mr-1">✨</span> {t('appTitle')}
        </div>
        
        <h1 className="text-4xl md:text-5xl lg:text-6xl font-bold tracking-tight mb-6 animate-fade-in">
          {t('heroTitle')}
        </h1>
        
        <p className="max-w-2xl text-lg md:text-xl text-gray-600 dark:text-gray-300 mb-10 animate-fade-in-up">
          {t('heroSubtitle')}
        </p>
        
        <div className="flex flex-col sm:flex-row space-y-4 sm:space-y-0 sm:space-x-4 animate-fade-in-up">
          <Button asChild size="lg" className="rounded-lg px-6 py-6 transition-all duration-300">
            <Link to="/chat">
              {t('getStarted')}
              <ArrowRight className="ml-2 h-4 w-4" />
            </Link>
          </Button>
          
          <Button asChild variant="outline" size="lg" className="rounded-lg px-6 py-6 border-2 transition-all duration-300">
            <Link to="/form">
              {t('learnMore')}
            </Link>
          </Button>
        </div>
      </div>
    </div>
  );
};

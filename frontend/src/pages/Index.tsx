
import React from 'react';
import { Navbar } from '@/components/Navbar';
import { Hero } from '@/components/Hero';
import { FeatureCard } from '@/components/FeatureCard';
import { useLanguage } from '@/utils/languageContext';
import { MessageSquare, Upload, TrendingUp, FileText } from 'lucide-react';

const Index = () => {
  const { t } = useLanguage();

  const features = [
    {
      title: t('aiAssistantTitle'),
      description: t('aiAssistantDesc'),
      icon: <MessageSquare className="h-5 w-5" />,
      link: "/chat",
      linkText: t('learnMore'),
      delay: 100,
    },
    {
      title: t('uploadTitle'),
      description: t('uploadDesc'),
      icon: <Upload className="h-5 w-5" />,
      link: "/upload",
      linkText: t('learnMore'),
      delay: 200,
    },
    {
      title: t('optimizationTitle'),
      description: t('optimizationDesc'),
      icon: <TrendingUp className="h-5 w-5" />,
      link: "/optimization",
      linkText: t('learnMore'),
      delay: 300,
    },
    {
      title: t('formTitle'),
      description: t('formDesc'),
      icon: <FileText className="h-5 w-5" />,
      link: "/form",
      linkText: t('learnMore'),
      delay: 400,
    },
  ];

  return (
    <div className="min-h-screen bg-background">
      <Navbar />
      <main>
        <Hero />
        
        <section className="py-16 md:py-24">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="text-center mb-16">
              <h2 className="text-3xl md:text-4xl font-bold tracking-tight mb-4">
                {t('featuresTitle')}
              </h2>
            </div>
            
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
              {features.map((feature, index) => (
                <FeatureCard
                  key={index}
                  title={feature.title}
                  description={feature.description}
                  icon={feature.icon}
                  link={feature.link}
                  linkText={feature.linkText}
                  delay={feature.delay}
                />
              ))}
            </div>
          </div>
        </section>
      </main>
    </div>
  );
};

export default Index;

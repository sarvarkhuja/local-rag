
import React from 'react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { useLanguage } from '@/utils/languageContext';
import { TaxOptimizationTip } from '@/utils/types';
import { LightbulbIcon, TrendingUp, Gauge } from 'lucide-react';
import { cn } from '@/lib/utils';

export const TaxOptimization: React.FC = () => {
  const { t, language } = useLanguage();

  // Mock optimization tips
  const tips: TaxOptimizationTip[] = [
    {
      id: '1',
      title: t('deductionRecommendation'),
      description: t('deductionDescription'),
      potentialSavings: '2,000,000 - 5,000,000 UZS',
      complexity: 'low',
    },
    {
      id: '2',
      title: t('vatRecommendation'),
      description: t('vatDescription'),
      potentialSavings: '10,000,000 - 20,000,000 UZS',
      complexity: 'medium',
    },
    {
      id: '3',
      title: t('employeeRecommendation'),
      description: t('employeeDescription'),
      potentialSavings: '15,000,000 - 30,000,000 UZS',
      complexity: 'high',
    },
  ];

  const getComplexityColor = (complexity: string) => {
    switch (complexity) {
      case 'low':
        return 'bg-green-100 text-green-800 dark:bg-green-900 dark:text-green-300';
      case 'medium':
        return 'bg-yellow-100 text-yellow-800 dark:bg-yellow-900 dark:text-yellow-300';
      case 'high':
        return 'bg-red-100 text-red-800 dark:bg-red-900 dark:text-red-300';
      default:
        return '';
    }
  };

  const getComplexityText = (complexity: string) => {
    switch (complexity) {
      case 'low':
        return t('easy');
      case 'medium':
        return t('medium');
      case 'high':
        return t('complex');
      default:
        return '';
    }
  };

  return (
    <div className="w-full max-w-4xl mx-auto space-y-8">
      <div className="space-y-2">
        <h2 className="text-3xl font-bold tracking-tight">{t('optimizationTitle')}</h2>
        <p className="text-muted-foreground">{t('optimizationSubtitle')}</p>
      </div>

      <div className="grid grid-cols-1 gap-6">
        {tips.map((tip, index) => (
          <Card 
            key={tip.id}
            className={cn(
              "glass-card overflow-hidden border-0 shadow-md transition-all duration-300 hover:shadow-lg",
              "opacity-0 animate-fade-in-up [animation-fill-mode:forwards]"
            )}
            style={{ animationDelay: `${index * 150}ms` }}
          >
            <CardHeader className="pb-2">
              <div className="flex justify-between items-start">
                <div className="flex items-center">
                  <div className="p-2 rounded-full bg-primary/10 text-primary mr-3">
                    <LightbulbIcon className="h-5 w-5" />
                  </div>
                  <CardTitle className="text-xl">{tip.title}</CardTitle>
                </div>
                <Badge 
                  variant="outline" 
                  className={cn(
                    "ml-2 text-xs font-medium whitespace-nowrap",
                    getComplexityColor(tip.complexity)
                  )}
                >
                  {getComplexityText(tip.complexity)}
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              <p className="text-muted-foreground">{tip.description}</p>
              
              <div className="flex flex-col sm:flex-row gap-4 pt-2">
                <div className="flex items-center px-4 py-2 rounded-lg bg-background/80">
                  <TrendingUp className="h-4 w-4 text-green-500 mr-2" />
                  <div>
                    <p className="text-xs text-muted-foreground">{t('savingsTitle')}</p>
                    <p className="font-medium">{tip.potentialSavings}</p>
                  </div>
                </div>
                
                <div className="flex items-center px-4 py-2 rounded-lg bg-background/80">
                  <Gauge className="h-4 w-4 text-blue-500 mr-2" />
                  <div>
                    <p className="text-xs text-muted-foreground">{t('complexityTitle')}</p>
                    <p className="font-medium">{getComplexityText(tip.complexity)}</p>
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
};

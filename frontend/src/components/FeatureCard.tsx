
import React from 'react';
import { Card, CardContent, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { cn } from '@/lib/utils';

interface FeatureCardProps {
  title: string;
  description: string;
  icon: React.ReactNode;
  link: string;
  linkText: string;
  className?: string;
  delay?: number;
}

export const FeatureCard: React.FC<FeatureCardProps> = ({
  title,
  description,
  icon,
  link,
  linkText,
  className,
  delay = 0
}) => {
  return (
    <Card className={cn(
      "glass-card overflow-hidden transition-all duration-500 hover:shadow-md hover:translate-y-[-4px]",
      `opacity-0 animate-fade-in-up [animation-delay:${delay}ms] [animation-fill-mode:forwards]`,
      className
    )}>
      <CardHeader className="pb-2">
        <div className="p-3 w-12 h-12 rounded-xl bg-primary/10 text-primary flex items-center justify-center mb-4">
          {icon}
        </div>
        <CardTitle className="text-xl font-semibold">{title}</CardTitle>
      </CardHeader>
      <CardContent>
        <p className="text-muted-foreground">{description}</p>
      </CardContent>
      <CardFooter>
        <Button asChild variant="ghost" className="p-0 hover:bg-transparent group">
          <Link to={link} className="flex items-center text-primary">
            <span>{linkText}</span>
            <ArrowRight className="ml-2 h-4 w-4 transition-transform group-hover:translate-x-1" />
          </Link>
        </Button>
      </CardFooter>
    </Card>
  );
};

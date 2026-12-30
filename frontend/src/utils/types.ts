
export type Language = 'en' | 'uz' | 'ru';

export interface Employee {
  name: string;
  position: string;
  salary: number;
  taxIdentificationNumber: string;
}

export interface BusinessFormData {
  companyName: string;
  taxIdentificationNumber: string;
  businessType: string;
  phoneNumber?: string; // Make phoneNumber optional
  revenue: number;
  expenses: {
    officeCosts: number;
    marketing: number;
    salaries: number;
    other: number;
  };
  employees: Employee[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
}

export interface TaxOptimizationTip {
  id: string;
  title: string;
  description: string;
  potentialSavings: string;
  complexity: 'low' | 'medium' | 'high';
}

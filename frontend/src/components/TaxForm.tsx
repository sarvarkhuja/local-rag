import React, { useState, useEffect } from 'react';
import { zodResolver } from "@hookform/resolvers/zod";
import { useForm } from "react-hook-form";
import * as z from "zod";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Form, FormControl, FormDescription, FormField, FormItem, FormLabel, FormMessage } from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useToast } from "@/components/ui/use-toast";
import { Plus, Trash2, FileDown, FileSpreadsheet, Phone } from "lucide-react";
import { useLanguage } from '@/utils/languageContext';
import { BusinessFormData, Employee } from '@/utils/types';
import { downloadXlsxFile } from '@/utils/formToXlsx';
import { useAuth } from '@/utils/authContext';
import { supabase } from '@/integrations/supabase/client';

export const TaxForm: React.FC = () => {
  const { t } = useLanguage();
  const { toast } = useToast();
  const { user } = useAuth();
  const [isGenerating, setIsGenerating] = useState(false);
  const [generated, setGenerated] = useState(false);
  const [userProfile, setUserProfile] = useState<{phone?: string} | null>(null);

  useEffect(() => {
    if (user) {
      fetchUserProfile();
    }
  }, [user]);

  const fetchUserProfile = async () => {
    if (!user) return;
    
    try {
      const { data, error } = await supabase
        .from('profiles')
        .select('phone')
        .eq('id', user.id)
        .single();
        
      if (error) {
        throw error;
      }
      
      if (data) {
        setUserProfile(data);
      }
    } catch (error) {
      console.error('Error fetching user profile:', error);
    }
  };

  const formSchema = z.object({
    companyName: z.string().min(2, { message: "Company name must be at least 2 characters." }),
    taxIdentificationNumber: z.string().min(9, { message: "TIN must be at least 9 characters." }),
    businessType: z.string().min(1, { message: "Please select a business type." }),
    phoneNumber: z.string().optional(),
    revenue: z.coerce.number().min(0, { message: "Revenue must be a positive number." }),
    expenses: z.object({
      officeCosts: z.coerce.number().min(0, { message: "Office costs must be a positive number." }),
      marketing: z.coerce.number().min(0, { message: "Marketing costs must be a positive number." }),
      salaries: z.coerce.number().min(0, { message: "Salaries must be a positive number." }),
      other: z.coerce.number().min(0, { message: "Other expenses must be a positive number." }),
    }),
    employees: z.array(
      z.object({
        name: z.string().min(2, { message: "Name must be at least 2 characters." }),
        position: z.string().min(2, { message: "Position must be at least 2 characters." }),
        salary: z.coerce.number().min(0, { message: "Salary must be a positive number." }),
        taxIdentificationNumber: z.string().min(9, { message: "TIN must be at least 9 characters." }),
      })
    ),
  });

  const form = useForm<z.infer<typeof formSchema>>({
    resolver: zodResolver(formSchema),
    defaultValues: {
      companyName: "",
      taxIdentificationNumber: "",
      businessType: "",
      phoneNumber: userProfile?.phone || "",
      revenue: 0,
      expenses: {
        officeCosts: 0,
        marketing: 0,
        salaries: 0,
        other: 0,
      },
      employees: [
        {
          name: "",
          position: "",
          salary: 0,
          taxIdentificationNumber: "",
        },
      ],
    },
  });

  useEffect(() => {
    if (userProfile?.phone) {
      form.setValue('phoneNumber', userProfile.phone);
    }
  }, [userProfile]);

  const watchEmployees = form.watch("employees");

  const addEmployee = () => {
    const newEmployee: Employee = {
      name: "",
      position: "",
      salary: 0,
      taxIdentificationNumber: "",
    };
    form.setValue("employees", [...watchEmployees, newEmployee]);
  };

  const removeEmployee = (index: number) => {
    const updatedEmployees = [...watchEmployees];
    updatedEmployees.splice(index, 1);
    form.setValue("employees", updatedEmployees);
  };

  const onSubmit = async (values: z.infer<typeof formSchema>) => {
    try {
      setIsGenerating(true);
      
      const formData: BusinessFormData = {
        companyName: values.companyName,
        taxIdentificationNumber: values.taxIdentificationNumber,
        businessType: values.businessType,
        phoneNumber: values.phoneNumber,
        revenue: values.revenue,
        expenses: {
          officeCosts: values.expenses.officeCosts,
          marketing: values.expenses.marketing,
          salaries: values.expenses.salaries,
          other: values.expenses.other
        },
        employees: values.employees.map(emp => ({
          name: emp.name,
          position: emp.position,
          salary: emp.salary,
          taxIdentificationNumber: emp.taxIdentificationNumber
        }))
      };
      
      await new Promise(resolve => setTimeout(resolve, 1500));
      
      await downloadXlsxFile(formData);
      
      setGenerated(true);
      toast({
        title: t('success'),
        description: t('downloadFile'),
      });
      
      if (user && values.phoneNumber && (!userProfile?.phone || userProfile.phone !== values.phoneNumber)) {
        try {
          await supabase
            .from('profiles')
            .upsert({
              id: user.id,
              phone: values.phoneNumber,
              updated_at: new Date().toISOString(),
            });
        } catch (error) {
          console.error('Error updating phone number:', error);
        }
      }
    } catch (error) {
      console.error('Error generating XLSX file:', error);
      toast({
        title: t('error'),
        description: "Failed to generate XLSX file",
        variant: "destructive",
      });
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <div className="w-full max-w-4xl mx-auto">
      <Card className="glass-card border-0 shadow-lg overflow-hidden">
        <CardHeader>
          <CardTitle>{t('formTitle')}</CardTitle>
          <CardDescription>{t('formSubtitle')}</CardDescription>
        </CardHeader>
        <CardContent>
          <Form {...form}>
            <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-8">
              <Tabs defaultValue="company" className="w-full">
                <TabsList className="grid grid-cols-3 mb-6">
                  <TabsTrigger value="company">{t('companyInfo')}</TabsTrigger>
                  <TabsTrigger value="financial">{t('financialInfo')}</TabsTrigger>
                  <TabsTrigger value="employees">{t('employeeInfo')}</TabsTrigger>
                </TabsList>
                
                <TabsContent value="company" className="space-y-6 animate-fade-in">
                  <div className="grid grid-cols-1 gap-6">
                    <FormField
                      control={form.control}
                      name="companyName"
                      render={({ field }) => (
                        <FormItem>
                          <FormLabel>{t('companyName')}</FormLabel>
                          <FormControl>
                            <Input {...field} />
                          </FormControl>
                          <FormMessage />
                        </FormItem>
                      )}
                    />
                    
                    <FormField
                      control={form.control}
                      name="taxIdentificationNumber"
                      render={({ field }) => (
                        <FormItem>
                          <FormLabel>{t('tin')}</FormLabel>
                          <FormControl>
                            <Input {...field} />
                          </FormControl>
                          <FormMessage />
                        </FormItem>
                      )}
                    />
                    
                    <FormField
                      control={form.control}
                      name="phoneNumber"
                      render={({ field }) => (
                        <FormItem>
                          <FormLabel className="flex items-center gap-1">
                            <Phone className="h-4 w-4" />
                            {t('phone')}
                          </FormLabel>
                          <FormControl>
                            <Input {...field} placeholder="+998 __ ___ __ __" />
                          </FormControl>
                          <FormMessage />
                        </FormItem>
                      )}
                    />
                    
                    <FormField
                      control={form.control}
                      name="businessType"
                      render={({ field }) => (
                        <FormItem>
                          <FormLabel>{t('businessType')}</FormLabel>
                          <Select onValueChange={field.onChange} defaultValue={field.value}>
                            <FormControl>
                              <SelectTrigger>
                                <SelectValue placeholder="Select business type" />
                              </SelectTrigger>
                            </FormControl>
                            <SelectContent>
                              <SelectItem value="individual">Individual Entrepreneur</SelectItem>
                              <SelectItem value="llc">Limited Liability Company</SelectItem>
                              <SelectItem value="jsc">Joint Stock Company</SelectItem>
                              <SelectItem value="partnership">Partnership</SelectItem>
                              <SelectItem value="other">Other</SelectItem>
                            </SelectContent>
                          </Select>
                          <FormMessage />
                        </FormItem>
                      )}
                    />
                  </div>
                </TabsContent>
                
                <TabsContent value="financial" className="space-y-6 animate-fade-in">
                  <div className="grid grid-cols-1 gap-6">
                    <FormField
                      control={form.control}
                      name="revenue"
                      render={({ field }) => (
                        <FormItem>
                          <FormLabel>{t('revenue')}</FormLabel>
                          <FormControl>
                            <Input type="number" {...field} />
                          </FormControl>
                          <FormMessage />
                        </FormItem>
                      )}
                    />
                    
                    <Separator className="my-2" />
                    <h3 className="text-sm font-medium text-muted-foreground">{t('expenses')}</h3>
                    
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <FormField
                        control={form.control}
                        name="expenses.officeCosts"
                        render={({ field }) => (
                          <FormItem>
                            <FormLabel>{t('officeCosts')}</FormLabel>
                            <FormControl>
                              <Input type="number" {...field} />
                            </FormControl>
                            <FormMessage />
                          </FormItem>
                        )}
                      />
                      
                      <FormField
                        control={form.control}
                        name="expenses.marketing"
                        render={({ field }) => (
                          <FormItem>
                            <FormLabel>{t('marketing')}</FormLabel>
                            <FormControl>
                              <Input type="number" {...field} />
                            </FormControl>
                            <FormMessage />
                          </FormItem>
                        )}
                      />
                      
                      <FormField
                        control={form.control}
                        name="expenses.salaries"
                        render={({ field }) => (
                          <FormItem>
                            <FormLabel>{t('salaries')}</FormLabel>
                            <FormControl>
                              <Input type="number" {...field} />
                            </FormControl>
                            <FormMessage />
                          </FormItem>
                        )}
                      />
                      
                      <FormField
                        control={form.control}
                        name="expenses.other"
                        render={({ field }) => (
                          <FormItem>
                            <FormLabel>{t('other')}</FormLabel>
                            <FormControl>
                              <Input type="number" {...field} />
                            </FormControl>
                            <FormMessage />
                          </FormItem>
                        )}
                      />
                    </div>
                  </div>
                </TabsContent>
                
                <TabsContent value="employees" className="space-y-6 animate-fade-in">
                  <div className="space-y-6">
                    <div className="flex justify-between items-center">
                      <h3 className="text-sm font-medium text-muted-foreground">{t('employeeInfo')}</h3>
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={addEmployee}
                        className="flex items-center"
                      >
                        <Plus className="h-4 w-4 mr-1" />
                        {t('addEmployee')}
                      </Button>
                    </div>
                    
                    {watchEmployees.map((_, index) => (
                      <Card key={index} className="border border-border bg-card/50">
                        <CardHeader className="p-4 pb-2 flex flex-row items-center justify-between space-y-0">
                          <h4 className="text-sm font-medium">
                            {t('employeeInfo')} #{index + 1}
                          </h4>
                          {watchEmployees.length > 1 && (
                            <Button
                              type="button"
                              variant="ghost"
                              size="icon"
                              onClick={() => removeEmployee(index)}
                              className="h-8 w-8 text-muted-foreground hover:text-destructive"
                            >
                              <Trash2 className="h-4 w-4" />
                              <span className="sr-only">{t('removeEmployee')}</span>
                            </Button>
                          )}
                        </CardHeader>
                        <CardContent className="p-4 pt-2 grid grid-cols-1 md:grid-cols-2 gap-4">
                          <FormField
                            control={form.control}
                            name={`employees.${index}.name`}
                            render={({ field }) => (
                              <FormItem>
                                <FormLabel>{t('employeeName')}</FormLabel>
                                <FormControl>
                                  <Input {...field} />
                                </FormControl>
                                <FormMessage />
                              </FormItem>
                            )}
                          />
                          
                          <FormField
                            control={form.control}
                            name={`employees.${index}.position`}
                            render={({ field }) => (
                              <FormItem>
                                <FormLabel>{t('position')}</FormLabel>
                                <FormControl>
                                  <Input {...field} />
                                </FormControl>
                                <FormMessage />
                              </FormItem>
                            )}
                          />
                          
                          <FormField
                            control={form.control}
                            name={`employees.${index}.salary`}
                            render={({ field }) => (
                              <FormItem>
                                <FormLabel>{t('salary')}</FormLabel>
                                <FormControl>
                                  <Input type="number" {...field} />
                                </FormControl>
                                <FormMessage />
                              </FormItem>
                            )}
                          />
                          
                          <FormField
                            control={form.control}
                            name={`employees.${index}.taxIdentificationNumber`}
                            render={({ field }) => (
                              <FormItem>
                                <FormLabel>{t('employeeTin')}</FormLabel>
                                <FormControl>
                                  <Input {...field} />
                                </FormControl>
                                <FormMessage />
                              </FormItem>
                            )}
                          />
                        </CardContent>
                      </Card>
                    ))}
                  </div>
                </TabsContent>
              </Tabs>
              
              <div className="flex justify-end">
                <Button
                  type="submit"
                  disabled={isGenerating}
                  className="flex items-center transition-all duration-300 hover:scale-[1.03]"
                >
                  {isGenerating ? (
                    <>
                      <svg className="animate-spin -ml-1 mr-2 h-4 w-4 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                      </svg>
                      {t('loading')}
                    </>
                  ) : generated ? (
                    <>
                      <FileDown className="mr-2 h-4 w-4" />
                      {t('downloadFile')}
                    </>
                  ) : (
                    <>
                      <FileSpreadsheet className="mr-2 h-4 w-4" />
                      {t('generateFile')}
                    </>
                  )}
                </Button>
              </div>
            </form>
          </Form>
        </CardContent>
      </Card>
    </div>
  );
};
